import { PIECES, SIDES } from "./game.js?v=rooms-1.3";

export function pieceTokenSvg(side, type, x, y) {
  const known = Object.hasOwn(PIECES, type);
  const color = side === "red" ? "red" : "green";
  return `<g class="piece-token ${color}${known ? "" : " hidden"}">
    <circle cx="${x}" cy="${y}" r="20"></circle>
    <text x="${x}" y="${y + 7}">${known ? PIECES[type] : "暗"}</text>
  </g>`;
}

export function capturedIconSvg(side, type, description) {
  const name = description || SIDES[side].name + (PIECES[type] || "暗子");
  const label = name.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
  return `<svg class="captured-icon" viewBox="0 0 44 44" role="img" aria-label="${label}">
    <title>${label}</title>${pieceTokenSvg(side, type, 22, 22)}
  </svg>`;
}
