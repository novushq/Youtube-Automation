export type PanDirection =
  | "left-to-right"
  | "right-to-left"
  | "up-to-down"
  | "down-to-up"
  | "static";

export interface VisualEffects {
  pan_direction: PanDirection;
  zoom_scale: number;
}

export interface SceneData {
  scene_id: number;
  narration_text: string;
  image_generation_prompt: string;
  visual_effects: VisualEffects;
  audio_duration_sec: number;
  audio_file_path: string;
  image_file_path: string;
}

export interface PipelineMeta {
  channel_niche: string;
  video_title: string;
  global_language: string;
  estimated_total_duration_sec: number;
}

export interface PipelineSchema {
  meta: PipelineMeta;
  scenes: SceneData[];
}

export interface CompositionProps {
  plan: PipelineSchema;
}
