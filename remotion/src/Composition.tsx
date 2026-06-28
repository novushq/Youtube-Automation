import React from "react";
import { AbsoluteFill, Sequence } from "remotion";
import { Scene, sceneDurationInFrames } from "./Scene";
import { CompositionProps } from "./types";

export const FPS = 30;
export const WIDTH = 1920;
export const HEIGHT = 1080;

export const YouTubeVideo: React.FC<CompositionProps> = ({ plan }) => {
  const scenes = plan.scenes;

  // Build cumulative frame offsets
  const offsets: number[] = [];
  let cursor = 0;
  for (const scene of scenes) {
    offsets.push(cursor);
    cursor += sceneDurationInFrames(scene);
  }

  return (
    <AbsoluteFill style={{ backgroundColor: "#000000" }}>
      {scenes.map((scene, i) => {
        const dur = sceneDurationInFrames(scene);
        return (
          <Sequence
            key={scene.scene_id}
            from={offsets[i]}
            durationInFrames={dur}
            name={`Scene ${scene.scene_id}`}
          >
            <Scene scene={scene} durationInFrames={dur} />
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};

export const totalDurationInFrames = (scenes: CompositionProps["plan"]["scenes"]): number => {
  return scenes.reduce((acc, s) => acc + sceneDurationInFrames(s), 0);
};
