export const API_BASE_URL =
  typeof window !== 'undefined'
    ? ''
    : (process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000');

const DEFAULT_HEADERS = {
  'ngrok-skip-browser-warning': 'true',
};

export type EngineId = 'seed-vc' | 'yingmusic' | 'hybrid-svc';

export interface HealthResponse {
  status: string;
  gpu_available: boolean;
  gpu_name: string;
  free_vram_gb: number;
  queue_length: number;
  active_jobs?: number;
}

export interface EngineInfo {
  id: EngineId;
  name: string;
  description: string;
}

export interface VoiceModelInfo {
  id: string;
  name: string;
  type: 'zero-shot' | 'preset';
  description: string;
}

export interface ModelsCatalogResponse {
  engines: EngineInfo[];
  models: VoiceModelInfo[];
}

export interface JobOptions {
  semitone_shift: number;
  diffusion_steps: number;
  inference_cfg_rate: number;
  output_format: 'mp3' | 'wav';
  use_karaoke: boolean;
  use_dereverb: boolean;
  reference_type: 'singing' | 'speaking';
}

export interface JobCreateResponse {
  job_id: string;
  engine: EngineId;
  model_id: string;
  status: string;
  upload_song_url: string;
  upload_sample_url: string;
}

export interface JobStatusResponse {
  job_id: string;
  engine: EngineId;
  engine_used?: EngineId | null;
  model_id?: string;
  status: 'CREATED' | 'UPLOADED' | 'QUEUED' | 'VALIDATING' | 'SEPARATING' | 'CONVERTING' | 'MIXING' | 'DONE' | 'FAILED';
  progress: number;
  message: string;
  applied_shift?: number;
  warnings?: string[];
  output_format?: 'mp3' | 'wav';
  reference_type?: 'singing' | 'speaking';
  elapsed_seconds: number;
  error?: string | null;
  outputs?: {
    final_mix_url: string;
    vocals_url: string;
    original_song_url: string;
  } | null;
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`, {
    method: 'GET',
    headers: DEFAULT_HEADERS,
  });
  if (!res.ok) {
    throw new Error(`Backend unreachable: HTTP ${res.status}`);
  }
  return res.json();
}

export async function getAvailableModels(): Promise<ModelsCatalogResponse> {
  const fallback: ModelsCatalogResponse = {
    engines: [
      { id: 'seed-vc', name: 'Seed-VC (Fast, Natural)', description: 'Fast zero-shot DiT conversion.' },
      { id: 'yingmusic', name: 'YingMusic-SVC (Cross-Gender)', description: 'Best for cross-gender and real songs.' },
      { id: 'hybrid-svc', name: 'Hybrid-SVC (DDSP + DiT)', description: 'Formant-locked harmonic scaffold + DiT refinement.' },
    ],
    models: [
      { id: 'zero-shot', name: 'Your Voice (Instant Zero-Shot)', type: 'zero-shot', description: 'Instant clone using your uploaded or recorded reference voice.' },
    ],
  };

  try {
    const res = await fetch(`${API_BASE_URL}/api/models`, {
      method: 'GET',
      headers: DEFAULT_HEADERS,
    });
    if (!res.ok) return fallback;
    const data = await res.json();
    return {
      engines: data.engines || fallback.engines,
      models: data.models || fallback.models,
    };
  } catch {
    return fallback;
  }
}

export async function createConversionJob(
  options: JobOptions,
  engine: EngineId = 'seed-vc',
  modelId: string = 'zero-shot'
): Promise<JobCreateResponse> {
  const res = await fetch(`${API_BASE_URL}/api/jobs`, {
    method: 'POST',
    headers: {
      ...DEFAULT_HEADERS,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      engine,
      model_id: modelId,
      options: { ...options, engine },
    }),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || `Failed to create job: HTTP ${res.status}`);
  }
  return res.json();
}

export async function uploadAudioFile(
  jobId: string,
  fileType: 'song' | 'sample',
  file: File | Blob,
  filename?: string
): Promise<{ status: string }> {
  const formData = new FormData();
  formData.append('file', file, filename || `${fileType}.wav`);

  const res = await fetch(`${API_BASE_URL}/api/jobs/${jobId}/upload/${fileType}`, {
    method: 'POST',
    headers: DEFAULT_HEADERS,
    body: formData,
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || `Upload failed for ${fileType}: HTTP ${res.status}`);
  }
  return res.json();
}

export async function startConversion(jobId: string, consent: boolean = true): Promise<{ status: string }> {
  const formData = new FormData();
  formData.append('consent', consent ? 'true' : 'false');

  const res = await fetch(`${API_BASE_URL}/api/jobs/${jobId}/start`, {
    method: 'POST',
    headers: DEFAULT_HEADERS,
    body: formData,
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || `Failed to start conversion: HTTP ${res.status}`);
  }
  return res.json();
}

export async function pollJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/jobs/${jobId}`, {
    method: 'GET',
    headers: DEFAULT_HEADERS,
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

export async function deleteJobData(jobId: string): Promise<{ deleted: boolean }> {
  const res = await fetch(`${API_BASE_URL}/api/jobs/${jobId}`, {
    method: 'DELETE',
    headers: DEFAULT_HEADERS,
  });
  if (!res.ok) {
    throw new Error(`Failed to delete job data: HTTP ${res.status}`);
  }
  return res.json();
}
