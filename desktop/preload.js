const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("ambiance", {
  setMode: (mode) => ipcRenderer.invoke("window:set-mode", mode),
  togglePin: () => ipcRenderer.invoke("window:toggle-pin"),
  minimize: () => ipcRenderer.invoke("window:minimize"),
  close: () => ipcRenderer.invoke("window:close"),
  quit: () => ipcRenderer.invoke("window:quit"),
  bringToFront: () => ipcRenderer.invoke("window:bring-to-front"),
  shouldOpenKeys: () => ipcRenderer.invoke("app:should-open-keys"),
  getPids: () => ipcRenderer.invoke("app:get-pids"),
  on: (channel, cb) => {
    const allowed = [
      "cmd:focus-command",
      "cmd:nope",
      "cmd:play-pause",
      "cmd:toggle-duck",
      "cmd:open-keys",
      "window:mode-changed",
    ];
    if (!allowed.includes(channel)) return;
    ipcRenderer.on(channel, (_ev, payload) => cb(payload));
  },
});
