const path = require("path");

module.exports = {
  apps: [
    {
      name: "trucktime",
      script: path.join(__dirname, ".venv", "Scripts", "python.exe"),
      args: "-m src",
      interpreter: "none",
      cwd: __dirname,
      autorestart: true,
      restart_delay: 10000,
      max_restarts: 10,
      env: {
        PYTHONUNBUFFERED: "1",
      },
    },
  ],
};
