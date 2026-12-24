const { app, BrowserWindow, Tray, Menu, ipcMain, nativeImage } = require("electron");
const fs = require("fs");
const path = require("path");

// Allow hotkeys and phone remote to start playback without a prior mouse click
app.commandLine.appendSwitch("autoplay-policy", "no-user-gesture-required");

const MODES = {
  normal: { width: 420, height: 266 },
  expanded: { width: 420, height: 556 },
  shade: { width: 420, height: 42 },
};

let mainWindow = null;
let tray = null;
let currentMode = "normal";
let alwaysOnTop = true;
let isQuitting = false;
const OPEN_KEYS_ON_BOOT =
  process.env.NEEDLEDROP_OPEN_KEYS === "1" ||
  process.env.AMBIANCE_OPEN_KEYS === "1" ||
  process.argv.includes("--open-keys");
const CAPTURE_IDX = process.argv.indexOf("--capture-screenshots");
const CAPTURE_DIR = CAPTURE_IDX >= 0 ? process.argv[CAPTURE_IDX + 1] : null;

if (!CAPTURE_DIR) {
  const gotLock = app.requestSingleInstanceLock();
  if (!gotLock) {
    app.quit();
  } else {
    app.on("second-instance", () => bringToFront());
  }
}

function makeTrayIcon() {
  const size = 16;
  const buf = Buffer.alloc(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      const border = x === 0 || y === 0 || x === size - 1 || y === size - 1;
      const bar =
        (x >= 3 && x <= 4 && y >= 8 && y <= 12) ||
        (x >= 6 && x <= 7 && y >= 5 && y <= 12) ||
        (x >= 9 && x <= 10 && y >= 3 && y <= 12) ||
        (x >= 12 && x <= 13 && y >= 7 && y <= 12);
      if (bar) {
        // BGRA neon green
        buf[i] = 0x66;
        buf[i + 1] = 0xff;
        buf[i + 2] = 0x00;
        buf[i + 3] = 0xff;
      } else if (border) {
        buf[i] = 0x6b;
        buf[i + 1] = 0x56;
        buf[i + 2] = 0x46;
        buf[i + 3] = 0xff;
      } else {
        buf[i] = 0x1a;
        buf[i + 1] = 0x14;
        buf[i + 2] = 0x10;
        buf[i + 3] = 0xff;
      }
    }
  }
  return nativeImage.createFromBitmap(buf, { width: size, height: size });
}

function sendCmd(channel, payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function bringToFront() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  if (!mainWindow.isVisible()) mainWindow.show();
  if (currentMode === "shade") setWindowMode("normal");
  mainWindow.moveTop();
  mainWindow.focus();
}

function setWindowMode(mode) {
  if (!mainWindow || mainWindow.isDestroyed()) return "normal";
  const target = MODES[mode] ? mode : "normal";
  currentMode = target;
  const { width, height } = MODES[target];
  mainWindow.setResizable(true);
  mainWindow.setSize(width, height, false);
  mainWindow.setResizable(false);
  sendCmd("window:mode-changed", target);
  return target;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: MODES.normal.width,
    height: MODES.normal.height,
    center: true,
    show: true,
    resizable: false,
    maximizable: false,
    frame: false,
    transparent: false,
    backgroundColor: "#1b1d24",
    alwaysOnTop,
    title: "NeedleDrop",
    icon: makeTrayIcon(),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.once("ready-to-show", () => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    mainWindow.show();
    mainWindow.moveTop();
    mainWindow.focus();
    if (OPEN_KEYS_ON_BOOT) {
      setTimeout(() => sendCmd("cmd:open-keys"), 250);
    }
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));
  if (CAPTURE_DIR) {
    const captureWithRetry = async (outPath, attempts = 6) => {
      for (let i = 0; i < attempts; i++) {
        const img = await mainWindow.webContents.capturePage();
        const buf = img.toPNG();
        if (buf && buf.length > 5000) {
          fs.writeFileSync(outPath, buf);
          return true;
        }
        await new Promise((r) => setTimeout(r, 350));
      }
      return false;
    };
    mainWindow.webContents.once("did-finish-load", () => {
      setTimeout(async () => {
        try {
          fs.mkdirSync(CAPTURE_DIR, { recursive: true });
          mainWindow.show();
          mainWindow.focus();
          await mainWindow.webContents.executeJavaScript(`
            const ib = document.getElementById("indexBadge");
            if (ib) ib.textContent = "INDEX: READY";
            const db = document.getElementById("duckBadge");
            if (db) { db.textContent = "DUCK: READY"; db.className = "duck-badge"; }
            const rb = document.getElementById("riffBtn");
            if (rb) { rb.textContent = "⚡ RIFF"; rb.classList.remove("radio-on"); }
            const cl = document.getElementById("connLed");
            if (cl) cl.classList.add("online");
          `);
          await new Promise((r) => setTimeout(r, 150));
          await captureWithRetry(path.join(CAPTURE_DIR, "deck.png"));
          sendCmd("cmd:open-keys");
          await new Promise((r) => setTimeout(r, 450));
          await captureWithRetry(path.join(CAPTURE_DIR, "keys.png"));
        } finally {
          isQuitting = true;
          app.quit();
        }
      }, 1200);
    });
  }
  mainWindow.on("close", (ev) => {
    if (!isQuitting) {
      ev.preventDefault();
      mainWindow.hide();
    }
  });
}

function createTray() {
  tray = new Tray(makeTrayIcon());
  tray.setToolTip("NeedleDrop Deck");
  const menu = Menu.buildFromTemplate([
    {
      label: "Show / Hide Deck",
      click: () => {
        if (!mainWindow) return;
        if (mainWindow.isVisible()) mainWindow.hide();
        else {
          mainWindow.show();
          mainWindow.focus();
        }
      },
    },
    {
      label: "Toggle Windowshade",
      click: () => {
        if (!mainWindow) return;
        if (!mainWindow.isVisible()) mainWindow.show();
        setWindowMode(currentMode === "shade" ? "normal" : "shade");
      },
    },
    { type: "separator" },
    { label: "Play / Pause", click: () => sendCmd("cmd:play-pause") },
    { label: "Nope (Skip & Steer)", click: () => sendCmd("cmd:nope") },
    { label: "Toggle Auto-Duck", click: () => sendCmd("cmd:toggle-duck") },
    {
      label: "Configure Keys...",
      click: () => {
        bringToFront();
        sendCmd("cmd:open-keys");
      },
    },
    { type: "separator" },
    {
      label: "Quit NeedleDrop",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
  tray.on("click", () => {
    if (!mainWindow) return;
    if (mainWindow.isVisible()) mainWindow.hide();
    else {
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

ipcMain.handle("window:set-mode", (_ev, mode) => setWindowMode(mode));
ipcMain.handle("window:toggle-pin", () => {
  alwaysOnTop = !alwaysOnTop;
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.setAlwaysOnTop(alwaysOnTop);
  }
  return alwaysOnTop;
});
ipcMain.handle("window:minimize", () => {
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.minimize();
});
ipcMain.handle("window:close", () => {
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.hide();
});
ipcMain.handle("window:bring-to-front", () => bringToFront());
ipcMain.handle("window:quit", () => {
  isQuitting = true;
  app.quit();
});
ipcMain.handle("app:should-open-keys", () => OPEN_KEYS_ON_BOOT);
ipcMain.handle("app:get-pids", () => {
  const pids = [process.pid];
  try {
    for (const m of app.getAppMetrics()) {
      if (m.pid) pids.push(m.pid);
    }
  } catch (_) {}
  return Array.from(new Set(pids));
});

app.whenReady().then(() => {
  createWindow();
  createTray();
});

app.on("window-all-closed", () => {
  if (isQuitting) app.quit();
});
