/**
 * Independent Text-to-Speech (TTS) Service.
 *
 * Decoupled from any specific UI component, textarea, or recognition pipeline.
 * Wraps the Web Speech API `speechSynthesis` with robust multi-language support
 * (Arabic, English, mixed language), lifecycle event subscriptions, and
 * safe text normalization for fluent pronunciation without mutating source text.
 */

export interface TTSOptions {
  voice?: SpeechSynthesisVoice | null;
  lang?: string;
  rate?: number;   // 0.5 to 2.0 (default 1.0)
  pitch?: number;  // 0.5 to 1.5 (default 1.0)
  volume?: number; // 0.0 to 1.0 (default 1.0)
  onStart?: () => void;
  onEnd?: () => void;
  onError?: (err: any) => void;
  onPause?: () => void;
  onResume?: () => void;
}

export interface TTSState {
  isSpeaking: boolean;
  isPaused: boolean;
  isAvailable: boolean;
  currentText: string;
  selectedVoice: SpeechSynthesisVoice | null;
  rate: number;
  pitch: number;
  volume: number;
}

type StateListener = (state: TTSState) => void;

class TTSService {
  private synth: SpeechSynthesis | null = null;
  private voices: SpeechSynthesisVoice[] = [];
  private listeners: Set<StateListener> = new Set();
  private currentUtterance: SpeechSynthesisUtterance | null = null;

  private state: TTSState = {
    isSpeaking: false,
    isPaused: false,
    isAvailable: false,
    currentText: '',
    selectedVoice: null,
    rate: 0.95,
    pitch: 1.0,
    volume: 1.0,
  };

  constructor() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      this.synth = window.speechSynthesis;
      this.state.isAvailable = true;
      this.initVoices();
      if (this.synth.onvoiceschanged !== undefined) {
        this.synth.onvoiceschanged = () => this.initVoices();
      }
    }
  }

  private initVoices(): void {
    if (!this.synth) return;
    this.voices = this.synth.getVoices();
    if (!this.state.selectedVoice && this.voices.length > 0) {
      const arVoice = this.getPreferredVoice('ar-SA');
      this.state.selectedVoice = arVoice || this.voices[0];
    }
    this.notify();
  }

  public getVoices(): SpeechSynthesisVoice[] {
    if (!this.synth) return [];
    if (this.voices.length === 0) {
      this.voices = this.synth.getVoices();
    }
    return this.voices;
  }

  public getVoicesForLanguage(langPrefix: string): SpeechSynthesisVoice[] {
    return this.getVoices().filter(v => v.lang.toLowerCase().startsWith(langPrefix.toLowerCase()));
  }

  private getPreferredVoice(language: string): SpeechSynthesisVoice | null {
    const languagePrefix = language.split('-')[0].toLowerCase();
    const matchingVoices = this.getVoicesForLanguage(languagePrefix);
    const selected = this.state.selectedVoice;
    if (selected?.lang.toLowerCase().startsWith(languagePrefix)) return selected;

    return matchingVoices.find((voice) =>
      /natural|neural|enhanced|premium/i.test(voice.name)
    ) ?? matchingVoices[0] ?? null;
  }

  public getState(): TTSState {
    return { ...this.state };
  }

  public subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    listener(this.getState());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notify(): void {
    const s = this.getState();
    this.listeners.forEach(l => {
      try {
        l(s);
      } catch (err) {
        console.error('[TTSService] Listener error:', err);
      }
    });
  }

  /**
   * Prepares text for speech synthesis without mutating the caller's text.
   * Handles consecutive whitespace, linebreaks, and non-phonetic punctuation.
   */
  public normalizeForSpeech(raw: string): string {
    if (!raw) return '';
    return raw
      .replace(/[\r\n]+/g, ' ')      // Replace line breaks with pauses
      .replace(/[_\-*#`~|\\\/]+/g, ' ') // Clean markdown / noisy syntax
      .replace(/\s{2,}/g, ' ')       // Condense multiple spaces
      .trim();
  }

  /**
   * Detects whether text primarily contains Arabic characters.
   */
  public hasArabic(text: string): boolean {
    return /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/.test(text);
  }

  /**
   * Speaks arbitrary text with configurable options.
   */
  public speak(text: string, options?: TTSOptions): void {
    if (!this.synth) {
      console.warn('[TTSService] SpeechSynthesis not supported by this browser.');
      return;
    }

    const cleaned = this.normalizeForSpeech(text);
    if (!cleaned) return;

    // Cancel any active speech cleanly before starting
    this.synth.cancel();

    const utterance = new SpeechSynthesisUtterance(cleaned);
    this.currentUtterance = utterance;

    // Determine language and voice
    const isAr = this.hasArabic(cleaned);
    const targetLang = options?.lang || (isAr ? 'ar-SA' : 'en-US');
    utterance.lang = targetLang;

    const voiceToUse = options?.voice?.lang.toLowerCase().startsWith(targetLang.split('-')[0].toLowerCase())
      ? options.voice
      : this.getPreferredVoice(targetLang);

    if (voiceToUse) {
      utterance.voice = voiceToUse;
    }

    utterance.rate = options?.rate ?? this.state.rate;
    utterance.pitch = options?.pitch ?? this.state.pitch;
    utterance.volume = options?.volume ?? this.state.volume;

    utterance.onstart = () => {
      this.state.isSpeaking = true;
      this.state.isPaused = false;
      this.state.currentText = cleaned;
      this.notify();
      options?.onStart?.();
    };

    utterance.onend = () => {
      this.state.isSpeaking = false;
      this.state.isPaused = false;
      this.currentUtterance = null;
      this.notify();
      options?.onEnd?.();
    };

    utterance.onerror = (evt) => {
      // Interrupted cancel is normal during user stop
      if (evt.error !== 'interrupted' && evt.error !== 'canceled') {
        console.warn('[TTSService] SpeechSynthesis error:', evt);
      }
      this.state.isSpeaking = false;
      this.state.isPaused = false;
      this.currentUtterance = null;
      this.notify();
      options?.onError?.(evt);
    };

    utterance.onpause = () => {
      this.state.isPaused = true;
      this.notify();
      options?.onPause?.();
    };

    utterance.onresume = () => {
      this.state.isPaused = false;
      this.notify();
      options?.onResume?.();
    };

    this.synth.speak(utterance);
  }

  public pause(): void {
    if (this.synth && this.state.isSpeaking && !this.state.isPaused) {
      this.synth.pause();
      this.state.isPaused = true;
      this.notify();
    }
  }

  public resume(): void {
    if (this.synth && this.state.isPaused) {
      this.synth.resume();
      this.state.isPaused = false;
      this.notify();
    }
  }

  public stop(): void {
    if (this.synth) {
      this.synth.cancel();
      this.state.isSpeaking = false;
      this.state.isPaused = false;
      this.currentUtterance = null;
      this.notify();
    }
  }

  public setVoice(voice: SpeechSynthesisVoice | null): void {
    this.state.selectedVoice = voice;
    this.notify();
  }

  public setRate(rate: number): void {
    this.state.rate = Math.max(0.5, Math.min(2.0, rate));
    this.notify();
  }

  public setPitch(pitch: number): void {
    this.state.pitch = Math.max(0.5, Math.min(1.5, pitch));
    this.notify();
  }

  public setVolume(volume: number): void {
    this.state.volume = Math.max(0.0, Math.min(1.0, volume));
    this.notify();
  }
}

export const ttsService = new TTSService();
export default ttsService;
