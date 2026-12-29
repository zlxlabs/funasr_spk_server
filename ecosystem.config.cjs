// PM2 ecosystem 配置 — PROD 环境
// Mac production: use the isolated MLX environment described in docs/部署.md.

module.exports = {
  apps: [
    {
      name: "funasr-server",
      cwd: __dirname,
      script: "run_server.py",
      interpreter: `${__dirname}/venv_qwen3_mlx/bin/python`,

      // Leave headroom for MLX and long-audio decoding on unified memory.
      autorestart: true,
      max_memory_restart: "24G",

      // Give workers time to release model and accelerator resources.
      kill_timeout: 10000,

      // PM2 日志(只记 stdout/stderr,业务日志走 prod/logs/funasr_server.log)
      out_file: `${__dirname}/logs/pm2-out.log`,
      error_file: `${__dirname}/logs/pm2-error.log`,
      merge_logs: true,
      time: true,

      env: {
        FUNASR_ENV: "prod",
        // 防御 PM2 client/daemon env 中可能残留的临时 TMPDIR(如 MCP 工具的 .ctx-mode-XXX)
        // 一旦原临时目录被清理,fork 出来的进程任何 tempfile 操作都会 ENOENT。
        // 显式钉到系统级稳定路径,确保子进程不会引用易失的临时目录。
        TMPDIR: "/tmp",
      },
    },
  ],
};
