import React from "react";
import { Composition } from "remotion";
import { YouTubeVideo, FPS, WIDTH, HEIGHT, totalDurationInFrames } from "./Composition";
import { CompositionProps } from "./types";

// Default props used in Remotion Studio preview.
// render.mjs overrides these with real execution_plan.json at render time.
const DEFAULT_PROPS: CompositionProps = {
  plan: {
    meta: {
      channel_niche: "preview",
      video_title: "Preview Video",
      global_language: "en-us",
      estimated_total_duration_sec: 30,
    },
    scenes: [
      {
        scene_id: 1,
        narration_text: "This is a preview scene. Replace with your actual execution plan.",
        image_generation_prompt: "",
        visual_effects: { pan_direction: "left-to-right", zoom_scale: 1.1 },
        audio_duration_sec: 5,
        audio_file_path: "",
        image_file_path: "",
      },
    ],
  },
};

export const Root: React.FC = () => {
  return (
    <Composition
      id="YouTubeVideo"
      component={YouTubeVideo}
      durationInFrames={totalDurationInFrames(DEFAULT_PROPS.plan.scenes)}
      fps={FPS}
      width={WIDTH}
      height={HEIGHT}
      defaultProps={DEFAULT_PROPS}
      calculateMetadata={async ({ props }) => ({
        durationInFrames: totalDurationInFrames(props.plan.scenes),
        props,
      })}
    />
  );
};
