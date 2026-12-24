const { app, BrowserWindow, session } = require('electron');
const http = require('node:http');
const net = require('node:net');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

let backendServer;
let isShuttingDown = false;

function findAvailablePort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.once('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const address = probe.address();
      if (!address || typeof address === 'string') {
        probe.close();
        reject(new Error('Could not determine a local port for DesertKn7.'));
        return;
      }
      probe.close((error) => {
        if (error) reject(error);
        else resolve(address.port);
      });
    });
  });
}

function waitForServer(url, attempts = 40) {
  return new Promise((resolve, reject) => {
    const check = (remaining) => {
      const request = http.get(url, (response) => {
        response.resume();
        if (response.statusCode === 200) {
          resolve();
        } else if (remaining > 0) {
          setTimeout(() => check(remaining - 1), 250);
        } else {
          reject(new Error(`DesertKn7 server returned HTTP ${response.statusCode}.`));
        }
      });
      request.setTimeout(1000, () => request.destroy(new Error('DesertKn7 server timed out.')));
      request.once('error', () => {
        if (remaining > 0) setTimeout(() => check(remaining - 1), 250);
        else reject(new Error('DesertKn7 server did not become ready.'));
      });
    };
    check(attempts);
  });
}

async function createWindow() {
  const port = await findAvailablePort();
  const appUrl = `http://127.0.0.1:${port}`;
  process.env.NODE_ENV = 'production';
  process.env.HOST = '127.0.0.1';
  process.env.PORT = String(port);
  process.env.VEKTOR_DIST_DIR = path.join(app.getAppPath(), 'dist');

  const backendPath = path.join(app.getAppPath(), 'desktop-dist', 'server.mjs');
  const backend = await import(pathToFileURL(backendPath).href);
  backendServer = await backend.serverReady;
  await waitForServer(appUrl);

  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    let isAppOrigin = false;
    try {
      isAppOrigin = new URL(webContents.getURL()).origin === appUrl;
    } catch {}
    callback(permission === 'media' && isAppOrigin);
  });

  const window = new BrowserWindow({
    width: 1280,
    height: 880,
    minWidth: 760,
    minHeight: 600,
    autoHideMenuBar: true,
    backgroundColor: '#f4f4f4',
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  window.webContents.on('render-process-gone', (_event, details) => {
    console.error('DesertKn7 renderer stopped:', details.reason);
  });
  await window.loadURL(appUrl);
}

app.whenReady().then(createWindow).catch((error) => {
  console.error('Unable to start DesertKn7 desktop app:', error);
  app.quit();
});

app.on('window-all-closed', () => app.quit());

app.on('before-quit', (event) => {
  if (!backendServer || isShuttingDown) return;
  event.preventDefault();
  isShuttingDown = true;
  backendServer.close(() => app.quit());
  backendServer.closeAllConnections?.();
});
