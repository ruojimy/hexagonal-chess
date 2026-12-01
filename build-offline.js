import { readFile, writeFile } from "node:fs/promises";

const outputName = "\u516d\u8fb9\u5f62\u56fd\u9645\u8c61\u68cb-\u79bb\u7ebf\u7248.html";
const title = "\u516d\u8fb9\u5f62\u56fd\u9645\u8c61\u68cb - \u79bb\u7ebf\u7248";

function stripModuleSyntax(source) {
  return source
    .replace(/^\uFEFF/, "")
    .replace(/^\s*import[\s\S]*?;\s*/gm, "")
    .replace(/^export /gm, "");
}

const style = await readFile("src/styles.css", "utf8");
const game = stripModuleSyntax(await readFile("src/game.js", "utf8"));
const linearLeafFeatures = stripModuleSyntax(await readFile("src/linearLeafFeatures.js", "utf8"));
const nnueLeafNet = stripModuleSyntax(await readFile("src/nnueLeafNet.js", "utf8"));
const tableEngine = stripModuleSyntax(await readFile("src/tableEngine.js", "utf8"));
const ai = stripModuleSyntax(await readFile("src/ai.js", "utf8"));
const worker = stripModuleSyntax(await readFile("src/evolution-worker.js", "utf8"));
const pieceIcons = stripModuleSyntax(await readFile("src/pieceIcons.js", "utf8"));
const app = stripModuleSyntax(await readFile("src/app.js", "utf8"));

const workerScript = `${game}\n\n${linearLeafFeatures}\n\n${nnueLeafNet}\n\n${tableEngine}\n\n${ai}\n\n${worker}`.replaceAll("</script", "<\\/script");
const script = `globalThis.__HEX_EVOLUTION_WORKER_SOURCE__ = ${JSON.stringify(workerScript)};\n\n${game}\n\n${linearLeafFeatures}\n\n${nnueLeafNet}\n\n${tableEngine}\n\n${ai}\n\n${pieceIcons}\n\n${app}`.replaceAll("</script", "<\\/script");

const html = `<!doctype html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>${title}</title>
    <style>
${style}
    </style>
  </head>
  <body>
    <div id="root"></div>
    <script>
${script}
    </script>
  </body>
</html>
`;

await writeFile(outputName, html, "utf8");
console.log(`Wrote ${outputName}`);
