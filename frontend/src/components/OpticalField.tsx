"use client";

import { useEffect, useRef } from "react";

// A deterministic illustration. One paint per mount, with motion handled by CSS.
function drawEye(ctx: CanvasRenderingContext2D) {
  let seed = 164;
  const rand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const tau = Math.PI * 2;
  const dot = (x: number, y: number, size: number, opacity: number) => {
    ctx.globalAlpha = Math.min(1, Math.max(0, opacity));
    ctx.beginPath();
    ctx.arc(x, y, size, 0, tau);
    ctx.fill();
  };
  ctx.clearRect(0, 0, 1600, 960);
  ctx.save();
  ctx.scale(2, 2);
  ctx.translate(400, 240);
  ctx.globalCompositeOperation = "lighter";
  ctx.fillStyle = "#56ffe1";
  for (let i = 0; i < 1450; i++) {
    dot(rand() * 800 - 400, rand() * 440 - 220, rand() ** 3 + .28, rand() * .28);
  }
  // Layer translucent ribbons along both lids, varying the depth at each end.
  for (const sign of [-1, 1]) {
    for (let row = -38; row <= 56; row++) {
      const t = row / 56;
      const depth = Math.exp(-Math.abs(t) * 2.8);
      ctx.fillStyle = row < 0 ? "#0fa4a8" : sign === 1 ? "#2696d2" : "#20d8b8";
      for (let i = 0; i < 235; i++) {
        const u = (i + (row & 1) * .5) / 234;
        const arc = Math.sin(Math.PI * u);
        const x = (u - .5) * (568 + 124 * t);
        const curve = arc * (sign < 0 ? 123 : 106) * (1 + t * .76);
        const y = sign * (curve + t * (31 * Math.cos(u * 9 + t * 2) + 24)
          + 5 * Math.sin(u * tau)) + 8;
        const jitter = t > 0 ? t * t * 13 : 0;
        const light = (.4 + .6 * Math.cos(5 * u + 2 * t + sign) ** 2) * depth;
        dot(x + (rand() - .5) * jitter, y + (rand() - .5) * jitter,
          (.5 + rand() * .85) * (.6 + depth * .46), light * (.32 + rand() * .6));
      }
    }
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  const iris = ctx.createRadialGradient(0, 0, 37, 0, 0, 116);
  iris.addColorStop(0, "#021421");
  iris.addColorStop(.24, "#064a4e");
  iris.addColorStop(.75, "#063445");
  iris.addColorStop(1, "#03151edb");
  ctx.fillStyle = iris;
  dot(0, 0, 115, .95);
  ctx.globalCompositeOperation = "lighter";
  for (let i = 0; i < 680; i++) {
    const theta = i / 680 * tau;
    const start = 46 + rand() * 9;
    const end = 110 - rand() ** 4 * 44;
    const twist = (rand() - .5) * .13;
    ctx.fillStyle = i % 4 === 1 ? "#51d5ff" : "#2cf6bf";
    const strength = .3 + rand() * .6;
    for (let r = start; r < end; r += 1.65 + rand() * 2) {
      const angle = theta + twist * (r - start) / 58 + .013 * Math.sin(r / 7 + theta * 18);
      const alpha = strength * (.15 + rand() * .69) * (r < 58 ? 1.75 : 1);
      dot(r * Math.cos(angle), r * Math.sin(angle), rand() * .94 + .24, alpha);
    }
  }
  ctx.strokeStyle = "#74ffe1";
  for (const r of [45, 50, 93, 109, 115, 128, 141, 160, 202]) {
    ctx.globalAlpha = r === 45 || r === 109 ? .7 : r < 142 ? .32 : .12;
    ctx.lineWidth = r === 45 ? 1.5 : .6;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, tau);
    ctx.stroke();
  }
  ctx.fillStyle = "#78ffdd";
  for (let i = 0; i < 180; i++) {
    const a = i * tau / 180;
    const length = i % 15 === 0 ? 13 : i % 5 === 0 ? 6 : 2;
    ctx.save();
    ctx.rotate(a);
    ctx.globalAlpha = i % 5 === 0 ? .8 : .36;
    ctx.fillRect(131, -.5, length, 1);
    ctx.restore();
  }
  // Corneal highlights and four focus corners.
  dot(-23, -24, 8, .97);
  dot(-8, -31, 3.2, .8);
  ctx.globalAlpha = .68;
  ctx.lineWidth = 1.4;
  for (const x of [-1, 1]) for (const y of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(x * 264, y * 152);
    ctx.lineTo(x * 284, y * 152);
    ctx.lineTo(x * 284, y * 132);
    ctx.stroke();
  }
  ctx.restore();
}

export default function OpticalField() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (ctx) drawEye(ctx);
  }, []);
  return <div className="optical-field" aria-hidden="true">
    <canvas ref={ref} width={1600} height={960} />
    <div className="optic-beam" />
  </div>;
}
