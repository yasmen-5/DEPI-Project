import React, { useState, useEffect } from 'react';
import { Volume2, VolumeX, Play, Pause, Square, FastForward, Sliders, Music, Globe } from 'lucide-react';
import ttsService, { TTSState } from '../services/ttsService';

interface TTSControlPanelProps {
  text: string;
  label?: string;
  editable?: boolean;
  onTextChange?: (newText: string) => void;
  compact?: boolean;
}

export const TTSControlPanel: React.FC<TTSControlPanelProps> = ({
  text,
  label = 'Text-to-Speech Engine',
  editable = false,
  onTextChange,
  compact = false,
}) => {
  const [ttsState, setTtsState] = useState<TTSState>(ttsService.getState());
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [showSettings, setShowSettings] = useState(false);

  useEffect(() => {
    const unsubscribe = ttsService.subscribe(setTtsState);
    const updateVoices = () => {
      setVoices(ttsService.getVoices());
    };
    updateVoices();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.onvoiceschanged = updateVoices;
    }
    return () => {
      unsubscribe();
    };
  }, []);

  const handlePlay = () => {
    if (ttsState.isPaused) {
      ttsService.resume();
    } else {
      ttsService.speak(text);
    }
  };

  const handlePause = () => {
    ttsService.pause();
  };

  const handleStop = () => {
    ttsService.stop();
  };

  const handleVoiceChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const voiceUri = e.target.value;
    const voice = voices.find((v) => v.voiceURI === voiceUri) || null;
    ttsService.setVoice(voice);
  };

  const isArabic = ttsService.hasArabic(text);

  return (
    <div className={`tts-control-panel ${compact ? 'compact' : ''}`}>
      <div className="tts-header">
        <div className="tts-title-group">
          <Volume2 className={`tts-icon ${ttsState.isSpeaking ? 'pulse' : ''}`} size={18} />
          <span className="tts-title">{label}</span>
          {ttsState.isSpeaking && (
            <span className={`tts-status-pill ${ttsState.isPaused ? 'paused' : 'speaking'}`}>
              {ttsState.isPaused ? 'PAUSED' : 'SPEAKING'}
            </span>
          )}
          {isArabic && <span className="tts-lang-badge">AR</span>}
        </div>
        <div className="tts-header-actions">
          <button
            type="button"
            className={`btn-icon ${showSettings ? 'active' : ''}`}
            onClick={() => setShowSettings(!showSettings)}
            title="TTS Voice & Speech Settings"
          >
            <Sliders size={15} />
          </button>
        </div>
      </div>

      {editable && onTextChange && (
        <div className="tts-editor-container">
          <textarea
            className="tts-textarea"
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder="Type or edit text to speak (Arabic or English)..."
            rows={3}
            dir={isArabic ? 'rtl' : 'ltr'}
          />
        </div>
      )}

      {showSettings && (
        <div className="tts-settings-pane">
          <div className="tts-setting-row">
            <label className="tts-setting-label">
              <Globe size={14} /> Voice:
            </label>
            <select
              className="tts-voice-select"
              value={ttsState.selectedVoice?.voiceURI || ''}
              onChange={handleVoiceChange}
            >
              {voices.length === 0 ? (
                <option value="">Default System Voice</option>
              ) : (
                voices.map((v) => (
                  <option key={v.voiceURI} value={v.voiceURI}>
                    {v.name} ({v.lang})
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="tts-sliders-grid">
            <div className="tts-slider-col">
              <div className="tts-slider-header">
                <span>Speed / Rate</span>
                <span>{ttsState.rate.toFixed(1)}x</span>
              </div>
              <input
                type="range"
                min="0.5"
                max="2.0"
                step="0.1"
                value={ttsState.rate}
                onChange={(e) => ttsService.setRate(parseFloat(e.target.value))}
                className="tts-range-slider"
              />
            </div>
            <div className="tts-slider-col">
              <div className="tts-slider-header">
                <span>Pitch</span>
                <span>{ttsState.pitch.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min="0.5"
                max="1.5"
                step="0.1"
                value={ttsState.pitch}
                onChange={(e) => ttsService.setPitch(parseFloat(e.target.value))}
                className="tts-range-slider"
              />
            </div>
          </div>
        </div>
      )}

      <div className="tts-buttons-row">
        {!ttsState.isSpeaking || ttsState.isPaused ? (
          <button
            type="button"
            className="btn btn-primary tts-btn"
            onClick={handlePlay}
            disabled={!text.trim()}
            title={ttsState.isPaused ? 'Resume Speech' : 'Speak Text'}
          >
            <Play size={15} />
            <span>{ttsState.isPaused ? 'Resume' : 'Speak'}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-warning tts-btn"
            onClick={handlePause}
            title="Pause Speech"
          >
            <Pause size={15} />
            <span>Pause</span>
          </button>
        )}

        <button
          type="button"
          className="btn btn-danger tts-btn"
          onClick={handleStop}
          disabled={!ttsState.isSpeaking}
          title="Stop Speech"
        >
          <Square size={15} />
          <span>Stop</span>
        </button>
      </div>
    </div>
  );
};

export default TTSControlPanel;
