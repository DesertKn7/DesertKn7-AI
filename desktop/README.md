# Linux desktop build

The Electron desktop shell packages the existing DesertKn7 web app and local server
as a Linux AppImage. The regular web and PWA build is unchanged.

```sh
npm install
npm run desktop:run
npm run desktop:dist
```

The installable AppImage is written to `release/`. Local face and voice recognition,
vault storage, and the offline agent need no environment variables. To use the
optional remote Gemini agent, set `GEMINI_API_KEY` in the environment before
starting the app. Camera and microphone access are requested by the desktop
window and are scoped to its local app origin.
