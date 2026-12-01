# 六边形国际象棋

一款参考普通国际象棋布局的六角棋盘变种，支持经典和揭棋规则、双人联机和 AI 对弈。熟悉国际象棋的玩家可以尝试在这里运用开局思路。

## 下载与联机

- [Windows 客户端](https://github.com/ruojimy/hexagonal-chess/releases/latest/download/HexChess-Windows-x64.exe)
- [Android 客户端](https://github.com/ruojimy/hexagonal-chess/releases/latest/download/HexChess-Android.apk)
- [公共大厅](https://47.119.190.111/)

打开客户端后，一人创建房间，另一人加入。Windows 客户端还可以在本机开启大厅，供局域网或具备连接条件的 IPv6 玩家直连。

## 规则与 AI

规则见 [规则总结](规则总结.md)。单机支持参数进化的 Alpha-Beta AI 和 AlphaZero AI。经典模式发布的 Alpha-Beta 冠军为第 11288 代，揭棋使用自己的参数。玩家可在大厅自愿使用本机算力训练并上传候选参数，候选须由作者复赛和发布。

## 本地运行

需要 Node.js 18 或更高版本。在项目目录运行 npm run online，然后在浏览器打开终端显示的地址。更多说明见 [联机说明](online/联机说明.md)。

## 测试

    npm run test:evolution-pipeline
    node scripts/test-online-lobby.mjs
    node scripts/test-native-champion.mjs

训练和构建客户端的说明与源码分别位于 alphazero/、native/ 和 online/。仓库包含当前模型和 AlphaZero 最新检查点。
