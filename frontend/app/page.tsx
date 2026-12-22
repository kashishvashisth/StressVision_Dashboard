"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Detection = {
  class_id: number;
  class_name: string;
  confidence: number;
  box: [number, number, number, number];
};

type PredictionResponse = {
  success: boolean;
  probability_high: number;
  detections: Detection[];
  detection_status: Record<string, boolean>;
  num_detections: number;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:5000";
const STRESS_THRESHOLD = 0.76;
const MAX_HISTORY = 300;

function percentile75(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * 0.75;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}





const stages = [
  { name: "Webcam", desc: "Camera input", icon: "◉" },
  { name: "React Frontend", desc: "Frame capture", icon: "▣" },
  { name: "Flask API", desc: "Inference request", icon: "⇄" },
  { name: "YOLO11n", desc: "Facial detection", icon: "⌗" },
  { name: "Custom CNN", desc: "Probability", icon: "⌁" },
  { name: "P75", desc: "Aggregation", icon: "▥" },
  { name: "LOW / HIGH", desc: "Final estimate", icon: "◈" },
];

export default function Home() {
  const [activePage, setActivePage] = useState("Dashboard");

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const durationIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const historyRef = useRef<number[]>([]);
  const inFlightRef = useRef(false);
  const startTimeRef = useRef<number | null>(null);

  const [cameraReady, setCameraReady] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [apiStatus, setApiStatus] = useState("NOT CONNECTED");
  const [error, setError] = useState("");
  const [frameCount, setFrameCount] = useState(0);
  const [duration, setDuration] = useState(0);
  const [currentProbability, setCurrentProbability] = useState<number | null>(null);
  const [sessionP75, setSessionP75] = useState<number | null>(null);
  const [sessionLevel, setSessionLevel] = useState("WAITING");
  const [detections, setDetections] = useState<Detection[]>([]);
  const [detectionStatus, setDetectionStatus] = useState<Record<string, boolean>>({
    Face: false, "Left Eye": false, "Right Eye": false, Mouth: false,
  });
  const [probabilityHistory, setProbabilityHistory] = useState<number[]>([]);


  const startCamera = useCallback(async () => {
    try {
      setError("");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraReady(true);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to access camera."
      );
      setCameraReady(false);
    }
  }, []);


  const captureFrame = useCallback(async () => {
    const video = videoRef.current;
    const captureCanvas = captureCanvasRef.current;

    if (!video || !captureCanvas || video.readyState < 2 || inFlightRef.current) return;

    inFlightRef.current = true;

    try {
      const width = video.videoWidth;
      const height = video.videoHeight;
      if (!width || !height) return;

      captureCanvas.width = width;
      captureCanvas.height = height;

      const context = captureCanvas.getContext("2d");
      if (!context) throw new Error("Unable to capture camera frame.");

      context.drawImage(video, 0, 0, width, height);

      const blob = await new Promise<Blob | null>((resolve) =>
        captureCanvas.toBlob(resolve, "image/jpeg", 0.85)
      );

      if (!blob) throw new Error("Could not encode camera frame.");

      const formData = new FormData();
      formData.append("image", blob, "frame.jpg");

      const controller = new AbortController();
      const timeoutId = window.setTimeout(() => controller.abort(), 60000);

      let response: Response;
      try {
        response = await fetch(`${API_URL}/predict`, {
          method: "POST",
          body: formData,
          signal: controller.signal,
        });
      } finally {
        window.clearTimeout(timeoutId);
      }

      const result = (await response.json()) as PredictionResponse & { error?: string };

      if (!response.ok || !result.success) {
        throw new Error(result.error || `Prediction failed (${response.status}).`);
      }

      setApiStatus("CONNECTED");
      setCurrentProbability(result.probability_high);
      setDetections(result.detections || []);
      setDetectionStatus(result.detection_status || {});

      const nextHistory = [...historyRef.current, result.probability_high].slice(-MAX_HISTORY);
      historyRef.current = nextHistory;
      setProbabilityHistory(nextHistory);
      setFrameCount((count) => count + 1);

      if (canvasRef.current) {
        const overlay = canvasRef.current;
        const overlayContext = overlay.getContext("2d");

        if (overlayContext) {
          overlay.width = width;
          overlay.height = height;
          overlayContext.clearRect(0, 0, width, height);
          overlayContext.strokeStyle = "#facc15";
          overlayContext.fillStyle = "#facc15";
          overlayContext.lineWidth = 2;
          overlayContext.font = "14px sans-serif";

          for (const item of result.detections || []) {
            const [x1, y1, x2, y2] = item.box;
            overlayContext.strokeRect(x1, y1, x2 - x1, y2 - y1);

            const label = `${item.class_name} ${(item.confidence * 100).toFixed(1)}%`;
            const labelY = Math.max(0, y1 - 23);
            const labelWidth = overlayContext.measureText(label).width + 10;

            overlayContext.fillRect(x1, labelY, labelWidth, 22);
            overlayContext.fillStyle = "#111827";
            overlayContext.fillText(label, x1 + 5, labelY + 15);
            overlayContext.fillStyle = "#facc15";
          }
        }
      }

      if (nextHistory.length >= 5) {
        const p75 = percentile75(nextHistory);
        setSessionP75(p75);
        setSessionLevel(p75 !== null && p75 >= STRESS_THRESHOLD ? "HIGH" : "LOW");
      }
    } catch (err) {
      setApiStatus("ERROR");
      setError(
        err instanceof Error
          ? err.name === "AbortError"
            ? "Analysis request timed out."
            : err.message
          : "Unable to analyze camera frame."
      );
    } finally {
      inFlightRef.current = false;
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setCameraReady(false);
  }, []);


  const startAnalysis = useCallback(async () => {
    if (isAnalyzing) return;

    try {
      setError("");
      setApiStatus("CONNECTING");

      const healthResponse = await fetch(`${API_URL}/health`);
      if (!healthResponse.ok) throw new Error("Analysis API is unavailable.");

      setApiStatus("CONNECTED");

      if (!streamRef.current) {
        await startCamera();
      }

      if (!streamRef.current) {
        throw new Error("Camera could not be started. Please allow camera access.");
      }

      historyRef.current = [];
      setProbabilityHistory([]);
      setFrameCount(0);
      setDuration(0);
      setCurrentProbability(null);
      setSessionP75(null);
      setSessionLevel("COLLECTING");
      setDetections([]);
      setDetectionStatus({
        Face: false,
        "Left Eye": false,
        "Right Eye": false,
        Mouth: false,
      });

      startTimeRef.current = Date.now();
      setIsAnalyzing(true);

      void captureFrame();
      intervalRef.current = setInterval(() => {
        void captureFrame();
      }, 1000);

      durationIntervalRef.current = setInterval(() => {
        if (startTimeRef.current !== null) {
          setDuration(Math.floor((Date.now() - startTimeRef.current) / 1000));
        }
      }, 1000);
    } catch (err) {
      setApiStatus("ERROR");
      setError(err instanceof Error ? err.message : "Unable to start analysis.");
    }
  }, [captureFrame, isAnalyzing, startCamera]);

  const stopAnalysis = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }

    if (durationIntervalRef.current) {
      clearInterval(durationIntervalRef.current);
      durationIntervalRef.current = null;
    }

    setIsAnalyzing(false);
    stopCamera();
  }, [stopCamera]);

  useEffect(() => {
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
      if (durationIntervalRef.current) clearInterval(durationIntervalRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);


  const formatDuration = (seconds: number) => {
    const minutes = Math.floor(seconds / 60).toString().padStart(2, "0");
    const remainingSeconds = (seconds % 60).toString().padStart(2, "0");
    return `${minutes}:${remainingSeconds}`;
  };

  const metrics = [
    { label: "FRAMES ANALYZED", value: String(frameCount), detail: "Total processed frames", icon: "▦" },
    { label: "SESSION DURATION", value: formatDuration(duration), detail: "Current analysis session", icon: "◷" },
    { label: "SESSION P75", value: sessionP75 === null ? "--" : `${(sessionP75 * 100).toFixed(1)}%`, detail: "Aggregated HIGH probability", icon: "⌁" },
    { label: "DECISION THRESHOLD", value: STRESS_THRESHOLD.toFixed(2), detail: "HIGH / LOW boundary", icon: "◎" },
  ];

  return (
    <div className="dashboard-shell">
      <aside className="sidebar">
        <div className="flex items-center gap-3 mb-3">
          <div className="brand-mark">S</div>
          <div>
            <div className="brand-name">STRESSVISION</div>
            <div className="brand-subtitle text-xs mt-1">AI VISUAL ANALYSIS</div>
          </div>
        </div>

        <p className="text-xs muted leading-relaxed mb-10">
          Computer-Vision-Based Visual Stress Analysis
        </p>

        <div className="section-label mb-3">Navigation</div>
        <div className="flex flex-col gap-2">
          <button
            className={`nav-button ${activePage === "Dashboard" ? "active" : ""}`}
            onClick={() => setActivePage("Dashboard")}
          >
            ◫ &nbsp; Dashboard
          </button>
          <button
            className={`nav-button ${activePage === "About" ? "active" : ""}`}
            onClick={() => setActivePage("About")}
          >
            ⓘ &nbsp; About
          </button>
        </div>

        <div className="mt-10 panel p-4">
          <div className="section-label mb-3">Analysis Info</div>
          <p className="text-sm text-slate-300">Facial cues</p>
          <p className="text-xs muted mt-1">↓</p>
          <p className="text-sm text-slate-300 mt-1">Visual stress estimate</p>
          <div className="border-t border-white/10 mt-4 pt-4">
            <div className="text-xs muted mb-2">OUTPUT STATES</div>
            <div className="flex gap-2">
              <span className="text-xs rounded-full px-3 py-1 text-emerald-300 bg-emerald-400/10">LOW</span>
              <span className="text-xs rounded-full px-3 py-1 text-pink-300 bg-pink-400/10">HIGH</span>
            </div>
          </div>
        </div>

        <div className="mt-8 text-xs muted leading-relaxed">
          <div className="text-slate-400 font-semibold mb-1">STRESSVISION</div>
          Research Prototype<br />Visual analysis system
        </div>
      </aside>

      <main className="main-content">
        {activePage === "Dashboard" ? (
          <>
            <header className="flex flex-wrap items-center justify-between gap-4 mb-8">
              <div>
                <div className="section-label mb-2">COMPUTER VISION • LIVE MONITORING</div>
                <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">
                  STRESS VISION DETECTION
                </h1>
                <p className="muted text-sm mt-2">
                  Real-time analysis of observable facial cues
                </p>
              </div>
              <div className="status-pill">
                <span className="status-dot" />
                MODEL READY
              </div>
            </header>

            <section className="grid grid-cols-1 xl:grid-cols-[1.35fr_0.85fr] gap-5 mb-5">
              <div className="panel p-5 sm:p-6">
                <div className="flex justify-between items-center gap-3 mb-5">
                  <div>
                    <h2 className="font-semibold text-lg">Live Webcam Analysis</h2>
                    <p className="muted text-xs mt-1">Real-time facial cue monitoring</p>
                  </div>
                  <span className="text-xs muted border border-white/10 rounded-full px-3 py-2">
                    {cameraReady ? "CAMERA ON" : "CAMERA OFF"}
                  </span>
                </div>

                <div className="camera-placeholder relative overflow-hidden">
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    className="w-full h-full min-h-[300px] object-contain"
                    style={{ display: cameraReady ? "block" : "none" }}
                  />
                  <canvas
                    ref={canvasRef}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  />
                  <canvas ref={captureCanvasRef} className="hidden" />
                  {!cameraReady && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-5">
                      <div className="text-5xl mb-4 opacity-70">▣</div>
                      <p className="text-sm text-slate-300 font-medium">Camera preview will appear here</p>
                      <p className="text-xs muted mt-2">Allow camera access to begin visual analysis</p>
                    </div>
                  )}
                </div>

                {error && (
                  <div role="alert" className="mt-3 rounded-lg border border-red-400/30 bg-red-400/10 p-3 text-sm text-red-200">
                    {error}
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3 mt-5">
                  <div className="flex items-center gap-2 text-xs muted">
                    <span className={`w-2 h-2 rounded-full ${cameraReady ? "bg-emerald-400" : "bg-slate-500"}`} />
                    {cameraReady ? "Camera connected" : "Waiting for camera connection"}
                  </div>
                  <button
                    onClick={isAnalyzing ? stopAnalysis : startAnalysis}
                    disabled={apiStatus === "CONNECTING"}
                    className="rounded-xl px-5 py-2.5 text-sm font-semibold bg-emerald-400/10 text-emerald-200 border border-emerald-300/20 hover:bg-emerald-400/20 disabled:opacity-50"
                  >
                    {apiStatus === "CONNECTING"
                      ? "Connecting..."
                      : isAnalyzing
                        ? "Stop Analysis"
                        : "Start Analysis"}
                  </button>
                </div>
              </div>

              <div className="panel p-5 sm:p-6 flex flex-col">
                <div className="section-label mb-3">SESSION ESTIMATION</div>
                <h2 className="text-lg font-semibold">Estimated Visual Stress Level</h2>

                <div className="flex-1 flex flex-col items-center justify-center py-9 text-center">
                  <div className={`w-36 h-36 rounded-full border-[7px] flex flex-col items-center justify-center ${
                    sessionLevel === "HIGH"
                      ? "border-pink-400/70"
                      : sessionLevel === "LOW"
                        ? "border-emerald-400/70"
                        : "border-slate-700/70"
                  }`}>
                    <span className="text-3xl font-bold text-slate-100">
                      {sessionP75 === null ? "--" : `${(sessionP75 * 100).toFixed(1)}%`}
                    </span>
                    <span className="text-xs muted mt-1">{sessionLevel}</span>
                  </div>
                  <p className="text-xs muted mt-5">
                    {sessionP75 === null
                      ? isAnalyzing ? "Collecting frames..." : "Start a session to see the estimate"
                      : "Session 75th percentile estimate"}
                  </p>
                </div>

                <div className="border-t border-white/10 pt-5 space-y-4">
                  <div>
                    <div className="flex justify-between text-sm mb-2">
                      <span className="muted">HIGH Stress Probability (P75)</span>
                      <span className="font-semibold">
                        {sessionP75 === null ? "--" : `${(sessionP75 * 100).toFixed(1)}%`}
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-700/70 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-pink-400 transition-all"
                        style={{ width: `${(sessionP75 ?? 0) * 100}%` }}
                      />
                    </div>
                  </div>
                  <div>
                    <div className="flex justify-between text-sm mb-2">
                      <span className="muted">Current Frame HIGH Probability</span>
                      <span className="font-semibold">
                        {currentProbability === null ? "--" : `${(currentProbability * 100).toFixed(1)}%`}
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-700/70 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-emerald-400 transition-all"
                        style={{ width: `${(currentProbability ?? 0) * 100}%` }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </section>

            <section className="panel p-5 sm:p-6 mb-5">
              <div className="flex flex-wrap justify-between items-center gap-3 mb-4">
                <div>
                  <h2 className="font-semibold">Detection Status</h2>
                  <p className="text-xs muted mt-1">YOLO11n facial feature detection</p>
                </div>
                <span className="text-xs muted">
                  {frameCount > 0 ? `${detections.length} DETECTIONS` : isAnalyzing ? "ANALYZING" : "AWAITING INPUT"}
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {["Face", "Left Eye", "Right Eye", "Mouth"].map((item) => {
                  const detected = Boolean(detectionStatus[item]);
                  return (
                    <span key={item} className="detection-chip">
                      <span className={`inline-block w-1.5 h-1.5 rounded-full mr-2 ${
                        detected ? "bg-emerald-400" : "bg-slate-500"
                      }`} />
                      {item} · {frameCount === 0 ? "Waiting" : detected ? "Detected" : "Not detected"}
                    </span>
                  );
                })}
              </div>
            </section>

            <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-5">
              {metrics.map((metric) => (
                <div className="panel p-5" key={metric.label}>
                  <div className="flex justify-between items-center mb-5">
                    <span className="section-label">{metric.label}</span>
                    <span className="text-xl text-emerald-300">{metric.icon}</span>
                  </div>
                  <div className="metric-value">{metric.value}</div>
                  <p className="text-xs muted mt-2">{metric.detail}</p>
                </div>
              ))}
            </section>

            <section className="grid grid-cols-1 xl:grid-cols-[1.2fr_0.8fr] gap-5 mb-5">
              <div className="panel p-5 sm:p-6">
                <div className="flex flex-wrap justify-between items-center gap-3 mb-5">
                  <div>
                    <h2 className="font-semibold">HIGH Probability</h2>
                    <p className="text-xs muted mt-1">Frame-level CNN probability trend</p>
                  </div>
                  <span className="text-xs muted">LIVE SESSION</span>
                </div>
                <div className="h-48 border border-white/10 rounded-xl p-3 relative">
                  {probabilityHistory.length > 0 ? (
                    <svg viewBox="0 0 600 180" preserveAspectRatio="none" className="w-full h-full overflow-visible">
                      <line x1="0" y1="53.6" x2="600" y2="53.6" stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="6 5" />
                      <text x="596" y="47" textAnchor="end" fill="#fbbf24" fontSize="10">0.76 threshold</text>
                      <polyline
                        fill="none"
                        stroke="#6ee7b7"
                        strokeWidth="3"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        points={probabilityHistory.map((value, index) => {
                          const x = probabilityHistory.length === 1 ? 300 : (index / (probabilityHistory.length - 1)) * 600;
                          const y = 160 - Math.max(0, Math.min(1, value)) * 140;
                          return `${x},${y}`;
                        }).join(" ")}
                      />
                      {probabilityHistory.length === 1 && (
                        <circle cx="300" cy={160 - Math.max(0, Math.min(1, probabilityHistory[0])) * 140} r="5" fill="#6ee7b7" />
                      )}
                    </svg>
                  ) : (
                    <div className="h-full flex items-center justify-center text-center">
                      <div>
                        <div className="text-3xl text-slate-500 mb-2">⌁</div>
                        <p className="text-sm muted">Chart will populate when frames are analyzed</p>
                      </div>
                    </div>
                  )}
                  <div className="absolute bottom-2 left-3 text-[10px] muted">0%</div>
                  <div className="absolute top-2 left-3 text-[10px] muted">100%</div>
                </div>
              </div>

              <div className="panel p-5 sm:p-6">
                <h2 className="font-semibold mb-2">Analysis Pipeline</h2>
                <p className="text-xs muted mb-5">From camera input to session estimate</p>
                <div className="space-y-2">
                  {stages.map((stage, index) => (
                    <div key={stage.name} className="flex items-center gap-3">
                      <div className="w-9 h-9 shrink-0 rounded-xl border border-emerald-300/15 bg-emerald-300/[0.06] flex items-center justify-center text-emerald-300">
                        {stage.icon}
                      </div>
                      <div className="flex-1">
                        <p className="text-sm font-medium">{stage.name}</p>
                        <p className="text-xs muted">{stage.desc}</p>
                      </div>
                      {index < stages.length - 1 && (
                        <span className="text-xs muted">↓</span>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </section>

            <section className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5">
              <div className="panel p-5">
                <div className="section-label mb-2">FACIAL CUE ANALYSIS</div>
                <h3 className="font-semibold mb-2">Observable Facial Features</h3>
                <p className="text-sm muted leading-relaxed">
                  YOLO11n identifies the face, left eye, right eye and mouth regions.
                  These detections support the visual analysis pipeline.
                </p>
              </div>
              <div className="panel p-5">
                <div className="section-label mb-2">SESSION ESTIMATION</div>
                <h3 className="font-semibold mb-2">Aggregated Prediction</h3>
                <p className="text-sm muted leading-relaxed">
                  Frame-level HIGH probabilities are aggregated using the 75th
                  percentile (P75). The session threshold is 0.76.
                </p>
              </div>
            </section>

            <footer className="text-center text-xs muted leading-relaxed py-5">
              Research prototype for visual analysis only. This system is not a
              clinical tool and does not provide a medical diagnosis.
            </footer>
          </>
        ) : (
          <section className="max-w-4xl">
            <div className="section-label mb-3">ABOUT THE PROJECT</div>
            <h1 className="text-3xl font-bold mb-4">StressVision</h1>
            <p className="muted leading-relaxed mb-8">
              StressVision is a computer-vision research prototype that analyzes
              observable facial cues and estimates visual stress probability.
            </p>
            <div className="panel p-6 mb-5">
              <h2 className="font-semibold text-lg mb-3">Project Overview</h2>
              <p className="muted text-sm leading-relaxed">
                The system uses YOLO11n to detect the face, left eye, right eye
                and mouth. A Custom CNN estimates HIGH visual-stress probability
                from the full frame. Frame probabilities are aggregated using
                the 75th percentile (P75), with a threshold of 0.76 for the
                LOW/HIGH session estimate.
              </p>
            </div>
            <div className="panel p-6">
              <h2 className="font-semibold text-lg mb-3">Research Prototype Disclaimer</h2>
              <p className="muted text-sm leading-relaxed">
                This project is intended for research and educational purposes.
                Facial appearance alone cannot establish a person&apos;s actual
                psychological state. Results should not be used for clinical
                diagnosis or high-stakes decisions.
              </p>
            </div>
            <button className="nav-button active mt-6 max-w-48" onClick={() => setActivePage("Dashboard")}>
              ← Back to Dashboard
            </button>
          </section>
        )}
      </main>
    </div>
  );
}
