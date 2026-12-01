$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $project
try {
  $common = @('package.json','online/server.mjs','online/lobby.html','online/lobby.js','online/lobby.css','online/solo.html','online/solo-worker.js','online/az-worker.js','online/az-layout.json','online/az-weights.bin','online/tf.min.js','online/TensorFlow-LICENSE','online/champion.json','online/arena-worker.js','online/联机说明.md','src/game.js','src/pieceIcons.js','src/app.js','src/styles.css','src/ai.js','src/tableEngine.js','src/nnueLeafNet.js','src/linearLeafFeatures.js','src/evolution-worker.js')
  tar.exe -acf online/hexchess-host.zip @common
  if ($LASTEXITCODE) { throw '房主包打包失败' }
  $out = Join-Path $env:TEMP 'hexchess-release.tgz'
  tar.exe -czf $out @common online/hexchess-host.zip
  if ($LASTEXITCODE) { throw '云端包打包失败' }
  Get-FileHash -Algorithm SHA256 -LiteralPath $out
} finally { Pop-Location }

