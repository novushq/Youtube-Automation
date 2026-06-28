import React from "react";
import { Audio, Img, interpolate, useCurrentFrame } from "remotion";
import { KenBurns } from "./KenBurns";
import { Subtitle } from "./Subtitle";
import { SceneData } from "./types";

const FPS = 30;

interface SceneProps {
  scene: SceneData;
  durationInFrames: number;
}

export const Scene: React.FC<SceneProps> = ({ scene, durationInFrames }) => {
  const frame = useCurrentFrame();

  // Cross-fade in from black over first 10 frames, out over last 10
  const fadeOpacity = interpolate(
    frame,
    [0, 10, durationInFrames - 10, durationInFrames],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const audioPath = scene.audio_file_path
    ? `static/${scene.audio_file_path.replace(/\\/g, "/")}`
    : null;

  const imagePath = scene.image_file_path
    ? `static/${scene.image_file_path.replace(/\\/g, "/")}`
    : null;

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        position: "relative",
        backgroundColor: "#ffffff",
        opacity: fadeOpacity,
      }}
    >
      {/* Background image with Ken Burns */}
      {imagePath && (
        <KenBurns
          panDirection={scene.visual_effects.pan_direction}
          zoomScale={scene.visual_effects.zoom_scale}
          durationInFrames={durationInFrames}
        >
          <Img
            src={imagePath}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
            }}
          />
        </KenBurns>
      )}

      {/* Scene number watermark (subtle) */}
      <div
        style={{
          position: "absolute",
          top: 20,
          right: 30,
          color: "rgba(255,255,255,0.25)",
          fontSize: 22,
          fontFamily: "monospace",
          fontWeight: 300,
        }}
      >
        {String(scene.scene_id).padStart(2, "0")}
      </div>

      {/* Kinetic subtitles */}
      <Subtitle
        text={scene.narration_text}
        durationInFrames={durationInFrames}
      />

      {/* Audio track */}
      {audioPath && (
        <Audio src={audioPath} startFrom={0} />
      )}
    </div>
  );
};

export const sceneDurationInFrames = (scene: SceneData): number => {
  const dur = scene.audio_duration_sec || 5;
  return Math.max(Math.round(dur * FPS), FPS); // min 1s
};
