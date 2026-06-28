import React from "react";
import { interpolate, useCurrentFrame } from "remotion";

const WORDS_PER_CHUNK = 6;
const BACKGROUND_COLOR = "rgba(0, 0, 0, 0.62)";

interface SubtitleProps {
  text: string;
  durationInFrames: number;
}

function chunkText(text: string, size: number): string[] {
  const words = text.trim().split(/\s+/);
  const chunks: string[] = [];
  for (let i = 0; i < words.length; i += size) {
    chunks.push(words.slice(i, i + size).join(" "));
  }
  return chunks.length ? chunks : [text];
}

export const Subtitle: React.FC<SubtitleProps> = ({ text, durationInFrames }) => {
  const frame = useCurrentFrame();
  const chunks = chunkText(text, WORDS_PER_CHUNK);
  const framesPerChunk = durationInFrames / chunks.length;
  const idx = Math.min(Math.floor(frame / framesPerChunk), chunks.length - 1);

  // Fade each chunk in/out smoothly
  const chunkStart = idx * framesPerChunk;
  const opacity = interpolate(
    frame - chunkStart,
    [0, 4, framesPerChunk - 4, framesPerChunk],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  return (
    <div
      style={{
        position: "absolute",
        bottom: 72,
        left: "8%",
        right: "8%",
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
        opacity,
      }}
    >
      <span
        style={{
          backgroundColor: BACKGROUND_COLOR,
          color: "#FFFFFF",
          fontSize: 52,
          fontFamily: "'Inter', 'Helvetica Neue', Arial, sans-serif",
          fontWeight: 700,
          lineHeight: 1.35,
          letterSpacing: "-0.5px",
          padding: "14px 28px",
          borderRadius: 12,
          textAlign: "center",
          maxWidth: "90%",
          display: "inline-block",
          textShadow: "0 2px 8px rgba(0,0,0,0.4)",
        }}
      >
        {chunks[idx]}
      </span>
    </div>
  );
};
