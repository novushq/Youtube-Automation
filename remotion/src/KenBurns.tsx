import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import { PanDirection } from "./types";

interface KenBurnsProps {
  panDirection: PanDirection;
  zoomScale: number;
  durationInFrames: number;
  children: React.ReactNode;
}

export const KenBurns: React.FC<KenBurnsProps> = ({
  panDirection,
  zoomScale,
  durationInFrames,
  children,
}) => {
  const frame = useCurrentFrame();

  const progress = interpolate(frame, [0, Math.max(durationInFrames - 1, 1)], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const scale = interpolate(progress, [0, 1], [1, zoomScale]);

  // Pan offset in percent of container (the container is 110% so 5% = full travel)
  let tx = 0;
  let ty = 0;

  switch (panDirection) {
    case "left-to-right":
      tx = interpolate(progress, [0, 1], [-4, 4]);
      break;
    case "right-to-left":
      tx = interpolate(progress, [0, 1], [4, -4]);
      break;
    case "up-to-down":
      ty = interpolate(progress, [0, 1], [-4, 4]);
      break;
    case "down-to-up":
      ty = interpolate(progress, [0, 1], [4, -4]);
      break;
    case "static":
    default:
      break;
  }

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        overflow: "hidden",
        position: "relative",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: "-5%",
          left: "-5%",
          width: "110%",
          height: "110%",
          transform: `scale(${scale}) translate(${tx}%, ${ty}%)`,
          transformOrigin: "center center",
          willChange: "transform",
        }}
      >
        {children}
      </div>
    </div>
  );
};
