import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Clipboard, Download, Languages, Mic, MicOff, Pause, Play, Search, Volume2, X } from 'lucide-react';
import ttsService from './services/ttsService';
import './KArSLToolsPage.css';

interface Sign {
  id: number;
  ar: string;
  label: string;
  en: string;
  cat: string;
  aliases: string[];
}

interface SignCard {
  sign: Sign;
  word: string;
  spelling: boolean;
  videoUrl: string;
  sourceDataset: string;
  filename: string;
}

interface ResolvedClip {
  term: string;
  clip_url: string;
  dataset: string;
  class_name: string;
  transliteration: string;
  filename: string;
  sign_id: number | null;
}

interface RecognitionResult {
  readonly length: number;
  readonly [index: number]: { readonly transcript: string };
}

interface RecognitionResultEvent extends Event {
  readonly resultIndex: number;
  readonly results: ArrayLike<RecognitionResult>;
}

interface RecognitionErrorEvent extends Event {
  readonly error: string;
}

interface BrowserRecognition {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: RecognitionResultEvent) => void) | null;
  onerror: ((event: RecognitionErrorEvent) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type RecognitionConstructor = new () => BrowserRecognition;
type RecognitionWindow = Window & {
  SpeechRecognition?: RecognitionConstructor;
  webkitSpeechRecognition?: RecognitionConstructor;
};

const normalize = (value: string) =>
  value.normalize('NFKC').replace(/[\u064B-\u065F\u0670]/g, '').trim().replace(/\s+/g, ' ').toLocaleLowerCase();

const clipUrlForSign = (signId: number) =>
  `/api/sign-videos/playback/karsl502/clips/${String(signId + 1).padStart(4, '0')}.mp4.h264.mp4`;

function isResolvedClip(value: unknown): value is ResolvedClip {
  if (!value || typeof value !== 'object') return false;
  const clip = value as Record<string, unknown>;
  return typeof clip.term === 'string' &&
    typeof clip.clip_url === 'string' &&
    typeof clip.dataset === 'string' &&
    typeof clip.class_name === 'string' &&
    typeof clip.transliteration === 'string' &&
    typeof clip.filename === 'string' &&
    (clip.sign_id === null || typeof clip.sign_id === 'number');
}

function isSignList(value: unknown): value is Sign[] {
  return Array.isArray(value) && value.every((item) =>
    typeof item?.id === 'number' &&
    typeof item?.ar === 'string' &&
    typeof item?.en === 'string' &&
    typeof item?.label === 'string' &&
    Array.isArray(item?.aliases)
  );
}

export default function KArSLToolsPage() {
  const [signs, setSigns] = useState<Sign[]>([]);
  const [assetError, setAssetError] = useState<string | null>(null);
  const [inputText, setInputText] = useState('');
  const [transcript, setTranscript] = useState('');
  const [speechLanguage, setSpeechLanguage] = useState('ar-SA');
  const [cards, setCards] = useState<SignCard[]>([]);
  const [sequenceCards, setSequenceCards] = useState<SignCard[]>([]);
  const [sequenceError, setSequenceError] = useState<string | null>(null);
  const [videoLookupError, setVideoLookupError] = useState<string | null>(null);
  const [isFindingSigns, setIsFindingSigns] = useState(false);
  const [isComposingSequence, setIsComposingSequence] = useState(false);
  const [compositionProgress, setCompositionProgress] = useState<{ current: number; total: number } | null>(null);
  const [composedVideoUrl, setComposedVideoUrl] = useState<string | null>(null);
  const [unknownWords, setUnknownWords] = useState<string[]>([]);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [copyMessage, setCopyMessage] = useState<string | null>(null);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isSpeechPaused, setIsSpeechPaused] = useState(false);
  const [freezeDuration, setFreezeDuration] = useState(0.5);
  const recognitionRef = useRef<BrowserRecognition | null>(null);
  const sequenceVideoRef = useRef<HTMLVideoElement | null>(null);
  const compositionGenerationRef = useRef(0);
  const compositionAbortRef = useRef<AbortController | null>(null);
  const composedVideoUrlRef = useRef<string | null>(null);
  const lookupRequestRef = useRef(0);

  const cancelComposition = () => {
    compositionGenerationRef.current += 1;
    compositionAbortRef.current?.abort();
    compositionAbortRef.current = null;
    setIsComposingSequence(false);
    setCompositionProgress(null);
    setSequenceCards([]);
  };

  const clearComposedVideo = () => {
    const video = sequenceVideoRef.current;
    video?.pause();
    video?.removeAttribute('src');
    video?.load();
    if (composedVideoUrlRef.current) URL.revokeObjectURL(composedVideoUrlRef.current);
    composedVideoUrlRef.current = null;
    setComposedVideoUrl(null);
    setSequenceCards([]);
  };

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/karsl/assets/signs.json', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Label request failed (HTTP ${response.status}).`);
        const payload: unknown = await response.json();
        if (!isSignList(payload)) throw new Error('The KArSL label file has an invalid format.');
        setSigns(payload);
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === 'AbortError') return;
        setAssetError(error instanceof Error ? error.message : 'Could not load KArSL labels.');
      });
    return () => {
      controller.abort();
      lookupRequestRef.current += 1;
      compositionGenerationRef.current += 1;
      compositionAbortRef.current?.abort();
      if (composedVideoUrlRef.current) URL.revokeObjectURL(composedVideoUrlRef.current);
      recognitionRef.current?.stop();
      ttsService.stop();
    };
  }, []);

  useEffect(() => {
    if (!composedVideoUrl) return;
    const video = sequenceVideoRef.current;
    if (!video) return;
    video.src = composedVideoUrl;
    video.muted = true;
    video.load();
    video.play().catch((error: unknown) => {
      setSequenceError(error instanceof Error ? error.message : 'The continuous video was created, but playback did not start.');
    });
  }, [composedVideoUrl]);

  const signsByKey = useMemo(() => {
    const words = new Map<string, Sign>();
    const letters = new Map<string, Sign>();
    for (const sign of signs) {
      const index = sign.cat === 'letters' ? letters : words;
      for (const value of [sign.ar, sign.label, sign.en, ...sign.aliases]) {
        const key = normalize(value);
        if (key) index.set(key, sign);
      }
    }
    return { words, letters };
  }, [signs]);

  const findSigns = async (sourceText: string) => {
    const requestId = ++lookupRequestRef.current;
    cancelComposition();
    clearComposedVideo();
    setSequenceError(null);
    setVideoLookupError(null);
    setCards([]);
    setUnknownWords([]);
    setIsFindingSigns(true);

    if (!sourceText.trim()) {
      setIsFindingSigns(false);
      return;
    }

    const normalizedSource = normalize(sourceText);
    const wholePhrase = signsByKey.words.get(normalizedSource);
    const tokens = sourceText.match(/[A-Za-z0-9\u0600-\u06FF]+/g) ?? [];
    const directSigns = tokens.map((word) => signsByKey.words.get(normalize(word)));
    let resolvedClips: Array<ResolvedClip | null> = [];
    let lookupError: string | null = null;
    try {
      const response = await fetch('/api/sign-videos/resolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          items: [
            { term: sourceText.trim(), sign_id: wholePhrase?.id ?? null },
            ...tokens.map((term, index) => ({ term, sign_id: directSigns[index]?.id ?? null })),
          ],
        }),
      });
      if (!response.ok) throw new Error(`Dataset video lookup failed (HTTP ${response.status}).`);
      const payload: unknown = await response.json();
      const resultsValue = payload && typeof payload === 'object'
        ? (payload as Record<string, unknown>).results
        : null;
      if (!Array.isArray(resultsValue) || resultsValue.length !== tokens.length + 1) {
        throw new Error('The dataset video lookup returned an invalid response.');
      }
      resolvedClips = resultsValue.map((item: unknown) => {
        if (item === null) return null;
        if (!isResolvedClip(item)) throw new Error('The dataset video lookup returned an invalid clip.');
        return item;
      });
    } catch (error: unknown) {
      lookupError =
        error instanceof Error
          ? `${error.message} Matching KArSL clips will be used where available.`
          : 'Dataset video lookup failed. Matching KArSL clips will be used where available.';
    }

    if (requestId !== lookupRequestRef.current) return;
    if (lookupError) setVideoLookupError(lookupError);

    const phraseClip = resolvedClips[0] ?? null;
    if (wholePhrase || phraseClip) {
      const phraseSign = wholePhrase ?? {
        id: -1,
        ar: phraseClip?.class_name ?? sourceText.trim(),
        label: phraseClip?.class_name ?? sourceText.trim(),
        en: phraseClip?.transliteration ?? '',
        cat: 'dataset-video',
        aliases: phraseClip?.transliteration ? [phraseClip.transliteration] : [],
      };
      setCards([{
        sign: phraseSign,
        word: sourceText.trim(),
        spelling: false,
        videoUrl: phraseClip?.clip_url ?? clipUrlForSign(phraseSign.id),
        sourceDataset: phraseClip?.dataset ?? 'KArSL-502',
        filename: phraseClip?.filename ?? `${String(phraseSign.id + 1).padStart(4, '0')}.mp4`,
      }]);
      setUnknownWords([]);
      setIsFindingSigns(false);
      return;
    }

    const found: SignCard[] = [];
    const unknown: string[] = [];
    for (let index = 0; index < tokens.length; index += 1) {
      const word = tokens[index];
      const direct = directSigns[index];
      const clip = resolvedClips[index + 1] ?? null;
      if (direct) {
        found.push({
          sign: direct,
          word,
          spelling: false,
          videoUrl: clip?.clip_url ?? clipUrlForSign(direct.id),
          sourceDataset: clip?.dataset ?? 'KArSL-502',
          filename: clip?.filename ?? `${String(direct.id + 1).padStart(4, '0')}.mp4`,
        });
        continue;
      }
      if (clip) {
        found.push({
          sign: {
            id: -1,
            ar: clip.class_name,
            label: clip.class_name,
            en: clip.transliteration,
            cat: 'dataset-video',
            aliases: [clip.transliteration],
          },
          word,
          spelling: false,
          videoUrl: clip.clip_url,
          sourceDataset: clip.dataset,
          filename: clip.filename,
        });
        continue;
      }

      if (/[\u0600-\u06FF]/.test(word)) {
        const letters = Array.from(word).map((letter) => signsByKey.letters.get(normalize(letter)));
        if (letters.length && letters.every((sign) => sign !== undefined)) {
          for (const sign of letters) {
            if (sign) {
              const letterClip = resolvedClips.find((candidate) => candidate?.sign_id === sign.id) ?? null;
              found.push({
                sign,
                word,
                spelling: true,
                videoUrl: letterClip?.clip_url ?? clipUrlForSign(sign.id),
                sourceDataset: letterClip?.dataset ?? 'KArSL-502',
                filename: letterClip?.filename ?? `${String(sign.id + 1).padStart(4, '0')}.mp4`,
              });
            }
          }
          continue;
        }
      }
      unknown.push(word);
    }
    if (requestId === lookupRequestRef.current) {
      setCards(found);
      setUnknownWords(unknown);
      setIsFindingSigns(false);
    }
  };

  const startSpeechRecognition = () => {
    setSpeechError(null);
    const browserWindow = window as RecognitionWindow;
    const Recognition = browserWindow.SpeechRecognition ?? browserWindow.webkitSpeechRecognition;
    if (!Recognition) {
      setSpeechError('Speech recognition is not supported by this browser. Try a current version of Chrome or Edge.');
      return;
    }
    try {
      const recognition = new Recognition();
      recognition.lang = speechLanguage;
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.onresult = (event) => {
        const parts: string[] = [];
        for (let index = event.resultIndex; index < event.results.length; index += 1) {
          const text = event.results[index][0]?.transcript;
          if (text) parts.push(text);
        }
        const nextTranscript = parts.join(' ').trim();
        if (nextTranscript) {
          setTranscript(nextTranscript);
          setInputText(nextTranscript);
          findSigns(nextTranscript);
        }
      };
      recognition.onerror = (event) => {
        const details: Record<string, string> = {
          'not-allowed': 'Microphone access was denied. Allow microphone access in browser settings.',
          'no-speech': 'No speech was detected. Try again in a quieter environment.',
          'audio-capture': 'No microphone is available to the browser.',
          network: 'Browser speech recognition could not reach its recognition service.',
        };
        setSpeechError(details[event.error] ?? `Speech recognition failed: ${event.error}.`);
        setIsListening(false);
      };
      recognition.onend = () => {
        setIsListening(false);
        recognitionRef.current = null;
      };
      recognitionRef.current = recognition;
      recognition.start();
      setIsListening(true);
    } catch (error) {
      setIsListening(false);
      setSpeechError(error instanceof Error ? error.message : 'Could not start speech recognition.');
    }
  };

  const stopSpeechRecognition = () => {
    recognitionRef.current?.stop();
    setIsListening(false);
  };

  const copyTranscript = async () => {
    if (!transcript) return;
    try {
      await navigator.clipboard.writeText(transcript);
      setCopyMessage('Transcript copied.');
    } catch {
      setCopyMessage('Clipboard access failed. Select and copy the transcript manually.');
    }
  };

  const speakText = (text: string) => {
    if (!text.trim()) return;
    if (!ttsService.getState().isAvailable) {
      setSpeechError('Speech synthesis is not available in this browser.');
      return;
    }
    setSpeechError(null);
    setIsSpeaking(true);
    setIsSpeechPaused(false);
    ttsService.speak(text, {
      lang: /[\u0600-\u06FF]/.test(text) ? 'ar-SA' : 'en-US',
      onEnd: () => { setIsSpeaking(false); setIsSpeechPaused(false); },
      onError: () => {
        setIsSpeaking(false);
        setIsSpeechPaused(false);
        setSpeechError('The browser could not synthesize this speech.');
      },
      onPause: () => setIsSpeechPaused(true),
      onResume: () => setIsSpeechPaused(false),
    });
  };

  const playSignSequence = async () => {
    if (!cards.length) return;
    const outputVideo = sequenceVideoRef.current;
    if (composedVideoUrl && outputVideo) {
      outputVideo.currentTime = 0;
      outputVideo.play().catch((error: unknown) => {
        setSequenceError(error instanceof Error ? error.message : 'Could not replay the continuous sign video.');
      });
      return;
    }

    cancelComposition();
    clearComposedVideo();
    setSequenceError(null);
    setSequenceCards(cards);
    setIsComposingSequence(true);
    setCompositionProgress({ current: cards.length, total: cards.length });
    const generation = compositionGenerationRef.current;
    const controller = new AbortController();
    compositionAbortRef.current = controller;

    try {
      const response = await fetch('/api/sign-videos/compose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clip_urls: cards.map((card) => card.videoUrl),
          freeze_duration: freezeDuration,
        }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const errorBody: unknown = await response.json().catch(() => null);
        const detail = errorBody && typeof errorBody === 'object'
          ? (errorBody as Record<string, unknown>).detail
          : null;
        throw new Error(typeof detail === 'string' ? detail : `Video composition failed (HTTP ${response.status}).`);
      }
      const videoBlob = await response.blob();
      if (generation !== compositionGenerationRef.current) return;
      if (videoBlob.type !== 'video/mp4') {
        throw new Error(`The server returned an unexpected video format: ${videoBlob.type || 'unknown'}.`);
      }
      if (!videoBlob.size) throw new Error('The continuous sign video was empty.');
      const videoUrl = URL.createObjectURL(videoBlob);
      composedVideoUrlRef.current = videoUrl;
      setComposedVideoUrl(videoUrl);
    } catch (error: unknown) {
      if (
        generation === compositionGenerationRef.current &&
        !(error instanceof DOMException && error.name === 'AbortError')
      ) {
        setSequenceError(error instanceof Error ? error.message : 'Could not create the continuous sign video.');
      }
    } finally {
      if (generation === compositionGenerationRef.current) {
        compositionAbortRef.current = null;
        setIsComposingSequence(false);
        setCompositionProgress(null);
      }
    }
  };

  return (
    <main className="karsl-tools">
      <header className="karsl-tools-header">
        <div className="karsl-tools-icon"><Languages size={24} /></div>
        <div>
          <h2>KArSL Sign & Speech Tools</h2>
          <p>Native tools in the ESL platform, powered by its local KArSL-502 labels and sign clips.</p>
        </div>
      </header>

      {assetError && <div className="karsl-alert karsl-alert-error">{assetError}</div>}

      <section className="karsl-tools-grid">
        <article className="karsl-tool-card">
          <h3><Mic size={18} /> Voice to text</h3>
          <label className="karsl-field-label" htmlFor="karsl-speech-language">Recognition language</label>
          <select
            id="karsl-speech-language"
            value={speechLanguage}
            onChange={(event) => setSpeechLanguage(event.target.value)}
          >
            <option value="ar-SA">Arabic</option>
            <option value="en-US">English</option>
          </select>
          <div className="karsl-action-row">
            <button className="karsl-button karsl-button-green" onClick={startSpeechRecognition} disabled={isListening}>
              <Mic size={16} /> Start microphone
            </button>
            <button className="karsl-button karsl-button-muted" onClick={stopSpeechRecognition} disabled={!isListening}>
              <MicOff size={16} /> Stop
            </button>
          </div>
          <textarea
            aria-label="Recognized transcription"
            value={transcript}
            onChange={(event) => {
              setTranscript(event.target.value);
              setInputText(event.target.value);
            }}
            placeholder="Your editable transcription appears here."
            rows={4}
          />
          <div className="karsl-action-row">
            <button className="karsl-button karsl-button-blue" onClick={copyTranscript} disabled={!transcript}>
              <Clipboard size={16} /> Copy transcript
            </button>
            <button className="karsl-button karsl-button-muted" onClick={() => { setTranscript(''); setCopyMessage(null); }}>
              <X size={16} /> Clear
            </button>
          </div>
          {copyMessage && <p className="karsl-helper">{copyMessage}</p>}
          {speechError && <p className="karsl-error-text">{speechError}</p>}
          <span className="karsl-helper">{isListening ? 'Listening…' : 'Microphone is idle.'}</span>
        </article>

        <article className="karsl-tool-card">
          <h3><Search size={18} /> Text to sign video</h3>
          <p className="karsl-helper">
          Searches complete words in KArSL and both local class-folder video datasets first. A matching
          example is selected randomly; only unmatched Arabic words are spelled with letter signs.
          Search Arabic labels or the transliterations used in video filenames.
          </p>
          <textarea
            aria-label="Text to convert into sign videos"
            value={inputText}
            onChange={(event) => setInputText(event.target.value)}
            placeholder="Type Arabic, a mapped English sign, or a filename transliteration."
            rows={4}
          />
          <div className="karsl-action-row">
            <button
              className="karsl-button karsl-button-yellow"
              onClick={() => findSigns(inputText)}
              disabled={isFindingSigns || !inputText.trim()}
            >
              <Search size={16} /> {isFindingSigns ? 'Searching datasets…' : 'Find sign videos'}
            </button>
            <button className="karsl-button karsl-button-muted" onClick={() => speakText(inputText)} disabled={!inputText.trim()}>
              <Volume2 size={16} /> Speak text
            </button>
            {isSpeaking && (
              <>
                <button
                  className="karsl-button karsl-button-muted"
                  onClick={() => isSpeechPaused ? ttsService.resume() : ttsService.pause()}
                >
                  {isSpeechPaused ? <Play size={16} /> : <Pause size={16} />}
                  {isSpeechPaused ? 'Resume' : 'Pause'}
                </button>
                <button
                  className="karsl-button karsl-button-muted"
                  onClick={() => { ttsService.stop(); setIsSpeaking(false); setIsSpeechPaused(false); }}
                >
                  <MicOff size={16} /> Stop speech
                </button>
              </>
            )}
          </div>
          {unknownWords.length > 0 && (
            <p className="karsl-alert karsl-alert-warning">
              Not in the offline vocabulary: {unknownWords.join(', ')}. Enter an Arabic translation to try
              matching or fingerspelling.
            </p>
          )}
          {videoLookupError && <p className="karsl-alert karsl-alert-error">{videoLookupError}</p>}
        </article>
      </section>

      <section className="karsl-results">
        <div className="karsl-results-heading">
          <h3>Sign video results</h3>
          <div className="karsl-action-row">
            <span>{cards.length} sign clip{cards.length === 1 ? '' : 's'}</span>
            <label className="karsl-field-label" htmlFor="freeze-duration">
              Freeze duration between signs (seconds)
            </label>
            <input
              id="freeze-duration"
              type="number"
              min="0"
              step="0.1"
              value={freezeDuration}
              onChange={(event) => {
                const parsed = Number(event.target.value);
                if (Number.isFinite(parsed) && parsed >= 0) {
                  setFreezeDuration(parsed);
                  if (composedVideoUrl) {
                    cancelComposition();
                    clearComposedVideo();
                  }
                }
              }}
            />
            <button
              className="karsl-button karsl-button-green"
              onClick={playSignSequence}
              disabled={!cards.length || isComposingSequence}
            >
              <Play size={16} /> {composedVideoUrl ? 'Replay continuous video' : 'Create one continuous video'}
            </button>
            {composedVideoUrl && (
              <a
                className="karsl-button karsl-button-blue"
                href={composedVideoUrl}
                download="sign-sequence.mp4"
              >
                <Download size={16} /> Download complete video
              </a>
            )}
            {isComposingSequence && (
              <button className="karsl-button karsl-button-muted" onClick={cancelComposition}>
                <X size={16} /> Cancel
              </button>
            )}
          </div>
        </div>
        {sequenceError && <p className="karsl-alert karsl-alert-error">{sequenceError}</p>}
        {isComposingSequence && compositionProgress && (
          <p className="karsl-helper" role="status">
            Combining {compositionProgress.current} sign clip{compositionProgress.total === 1 ? '' : 's'}
            into one seekable MP4 on the server.
          </p>
        )}
        {sequenceCards.length > 0 && (
          <div className="karsl-composed-video">
            <h4>Single continuous sign video</h4>
            {composedVideoUrl ? (
              <video
                ref={sequenceVideoRef}
                controls
                playsInline
                preload="metadata"
                muted
                src={composedVideoUrl}
                onError={() => setSequenceError('The composed MP4 could not be played by this browser.')}
              />
            ) : (
              <p className="karsl-helper">
                The selected clips will be rendered into one seekable MP4 before playback.
              </p>
            )}
          </div>
        )}
        {cards.length === 0 ? (
          <p className="karsl-helper">Matching signs will appear here. Camera sign-to-text predictions are available from the Recognition Platform using the KArSL-502 model.</p>
        ) : (
          <div className="karsl-sign-grid">
            {cards.map(({ sign, word, spelling, videoUrl, sourceDataset, filename }, index) => {
              const clipNumber = String(sign.id + 1).padStart(4, '0');
              return (
                <article className="karsl-sign-card" key={`${sign.id}-${index}`}>
                  <video
                    controls
                    playsInline
                    preload="metadata"
                    poster={sourceDataset === 'KArSL-502' ? `/api/karsl/assets/clips/${clipNumber}.jpg` : undefined}
                    src={videoUrl}
                  />
                  <div className="karsl-sign-card-content">
                    <div className="karsl-sign-title">
                      <strong lang="ar" dir="rtl">{sign.ar}</strong>
                      <span>{sign.en}</span>
                    </div>
                    <small>
                      {spelling ? `Letter in “${word}”` : sign.cat} · {sourceDataset} · {filename}
                    </small>
                    <button className="karsl-button karsl-button-blue" onClick={() => speakText(sign.ar)}>
                      <Volume2 size={15} /> Speak Arabic sign
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </main>
  );
}
