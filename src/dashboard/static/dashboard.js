/* TruckTime Andon dashboard — polling, 1s timer, theme toggle & Chart.js */

(function () {
  "use strict";

  const POLL_MS = (window.TRUCKTIME_POLL_SECONDS || 10) * 1000;

  let currentPayload = window.TRUCKTIME_INITIAL || null;
  let lastSyncMs = Date.now();
  let serverTimeOffsetMs = 0;
  let waitChart = null;

  function pad2(n) {
    return String(Math.floor(Math.max(0, n))).padStart(2, "0");
  }

  function formatHms(totalSeconds) {
    const s = Math.max(0, Math.floor(totalSeconds));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = s % 60;
    return `${pad2(h)}:${pad2(m)}:${pad2(sec)}`;
  }

  function formatDurationLabel(totalSeconds) {
    const mins = Math.floor(Math.max(0, totalSeconds) / 60);
    if (mins < 1) return "<1 min";
    if (mins < 60) return `${mins} min`;
    const h = Math.floor(mins / 60);
    const m = mins % 60;
    return `${h} h ${pad2(m)} min`;
  }

  function computeStatus(elapsedSeconds, thresholds) {
    if (elapsedSeconds === null || elapsedSeconds === undefined) return "idle";
    if (elapsedSeconds >= thresholds.red_minutes * 60) return "red";
    if (elapsedSeconds >= thresholds.yellow_minutes * 60) return "yellow";
    return "green";
  }

  function getCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function updateThemeIcons() {
    const theme = document.documentElement.getAttribute("data-theme") || "light";
    const moon = document.getElementById("theme-icon-moon");
    const sun = document.getElementById("theme-icon-sun");
    if (moon && sun) {
      moon.style.display = theme === "dark" ? "none" : "block";
      sun.style.display = theme === "dark" ? "block" : "none";
    }
  }

  function initThemeToggle() {
    updateThemeIcons();
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    btn.addEventListener("click", function () {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("trucktime-theme", next);
      updateThemeIcons();
      if (currentPayload) {
        renderChart(currentPayload);
      }
    });
  }

  function updateHeaderClock() {
    const el = document.getElementById("header-clock");
    if (!el) return;
    const now = new Date(Date.now() + serverTimeOffsetMs);
    const d = `${pad2(now.getDate())}/${pad2(now.getMonth() + 1)}/${now.getFullYear()}`;
    const t = `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
    el.textContent = `${d} · ${t}`;
  }

  function renderHero(payload, liveElapsed) {
    const card = document.getElementById("hero-card");
    const label = document.getElementById("hero-status-label");
    const plateWrap = document.getElementById("hero-plate-wrap");
    const arrival = document.getElementById("hero-arrival-time");
    const timer = document.getElementById("hero-timer");
    const syncWarn = document.getElementById("sync-warning-link");
    if (!card || !label || !plateWrap || !arrival || !timer) return;

    const status = payload.active_stay
      ? computeStatus(liveElapsed, payload.thresholds)
      : "idle";

    card.className = `hero-card status-${status}`;
    label.textContent = payload.active_stay ? "EN PLANTA" : "SIN CAMIÓN EN PLANTA";

    plateWrap.replaceChildren();
    if (payload.active_stay) {
      const badge = document.createElement("span");
      badge.className = `plate-badge plate-lg ${payload.active_stay.plate_style}`;
      badge.textContent = payload.active_stay.display_plate;
      plateWrap.appendChild(badge);
      arrival.textContent = payload.active_stay.llegada_time;
      timer.textContent = formatHms(liveElapsed);
    } else {
      const msg = document.createElement("span");
      msg.className = "idle-message";
      msg.textContent = "ESPERANDO INGRESO";
      plateWrap.appendChild(msg);
      arrival.textContent = "--:--:--";
      timer.textContent = "--:--:--";
    }

    if (syncWarn) {
      if (payload.model_sync && payload.model_sync.status !== "ok") {
        syncWarn.classList.remove("hidden");
      } else {
        syncWarn.classList.add("hidden");
      }
    }
  }

  function renderTable(payload) {
    const tbody = document.getElementById("stays-tbody");
    if (!tbody) return;
    tbody.replaceChildren();

    if (!payload.stays || payload.stays.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "empty-table";
      td.textContent = "Sin registros en las últimas 8 horas.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const stay of payload.stays) {
      const tr = document.createElement("tr");
      if (stay.is_active) {
        tr.className = `row-active status-${stay.status}`;
      }

      const tdPlate = document.createElement("td");
      const plate = document.createElement("span");
      plate.className = `plate-badge plate-md ${stay.plate_style}`;
      plate.textContent = stay.display_plate;
      tdPlate.appendChild(plate);

      const tdArrival = document.createElement("td");
      tdArrival.className = "mono-cell";
      tdArrival.textContent = stay.llegada_time;

      const tdExit = document.createElement("td");
      if (stay.is_active) {
        const pill = document.createElement("span");
        pill.className = "active-pill";
        pill.textContent = "En planta";
        tdExit.appendChild(pill);
      } else {
        tdExit.className = "mono-cell";
        tdExit.textContent = stay.salida_time || "--:--:--";
      }

      const tdDur = document.createElement("td");
      const durWrap = document.createElement("span");
      durWrap.className = `duration-cell duration-${stay.status}`;
      const dot = document.createElement("span");
      dot.className = `status-dot dot-${stay.status}`;
      const durText = document.createElement("span");
      durText.textContent = stay.duration_label;
      durWrap.appendChild(dot);
      durWrap.appendChild(durText);
      tdDur.appendChild(durWrap);

      tr.appendChild(tdPlate);
      tr.appendChild(tdArrival);
      tr.appendChild(tdExit);
      tr.appendChild(tdDur);
      tbody.appendChild(tr);
    }
  }

  function renderChartPlatesStrip(chart, points) {
    const strip = document.getElementById("chart-plates-strip");
    if (!strip || !chart || !chart.scales || !chart.scales.x) return;
    strip.replaceChildren();
    const xScale = chart.scales.x;
    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const xPx = xScale.getPixelForValue(i);
      if (!Number.isFinite(xPx)) continue;
      const item = document.createElement("div");
      item.className = "chart-plate-item";
      item.style.left = `${xPx / getRootFontSize()}rem`;
      const timeEl = document.createElement("span");
      timeEl.className = "chart-plate-time";
      timeEl.textContent = pt.llegada_short;
      const badge = document.createElement("span");
      badge.className = `plate-badge plate-sm ${pt.plate_style}`;
      badge.textContent = pt.display_plate;
      item.appendChild(timeEl);
      item.appendChild(badge);
      strip.appendChild(item);
    }
  }

  function getRootFontSize() {
    return parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  }

  function rem(value) {
    return value * getRootFontSize();
  }

  let hasScrolledInitial = false;
  const MIN_POINT_SPACING_REM = 8.75;

  const thresholdLinesPlugin = {
    id: "thresholdLines",
    afterRender(chart, _args, pluginOptions) {
      renderChartPlatesStrip(chart, pluginOptions.points || []);
    },
    afterDatasetsDraw(chart, _args, pluginOptions) {
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.y) return;
      const yScale = scales.y;

      const lines = [
        { value: pluginOptions.yellow, color: pluginOptions.yellowColor, label: `${pluginOptions.yellow} min` },
        { value: pluginOptions.red, color: pluginOptions.redColor, label: `${pluginOptions.red} min` },
      ];

      ctx.save();
      for (const line of lines) {
        const y = yScale.getPixelForValue(line.value);
        if (y < chartArea.top || y > chartArea.bottom) continue;
        ctx.beginPath();
        ctx.setLineDash([5, 5]);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = line.color;
        ctx.moveTo(chartArea.left, y);
        ctx.lineTo(chartArea.right, y);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.font = "700 14px ui-monospace, monospace";
        ctx.fillStyle = line.color;
        ctx.textAlign = "right";
        ctx.fillText(line.label, chartArea.right - 2, y - 6);
      }

      // Draw point value labels & active callout
      const meta = chart.getDatasetMeta(0);
      const pointsData = pluginOptions.points || [];
      meta.data.forEach((elem, i) => {
        const pt = pointsData[i];
        if (!pt) return;
        const mins = Math.round(pt.duration_minutes);
        if (pt.is_active) {
          ctx.beginPath();
          ctx.arc(elem.x, elem.y, 16, 0, Math.PI * 2);
          ctx.strokeStyle = pluginOptions.statusColors[pt.status] || pluginOptions.yellowColor;
          ctx.lineWidth = 3;
          ctx.globalAlpha = 0.55;
          ctx.stroke();
          ctx.globalAlpha = 1;

          const text = `${mins} m · Activo`;
          ctx.font = "800 14px ui-monospace, monospace";
          const tw = ctx.measureText(text).width + 18;
          const bx = Math.min(Math.max(elem.x - tw / 2, chartArea.left), chartArea.right - tw);
          const by = Math.max(elem.y - 44, chartArea.top);
          ctx.fillStyle = pluginOptions.calloutBg;
          ctx.strokeStyle = pluginOptions.statusColors[pt.status] || pluginOptions.yellowColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.roundRect(bx, by, tw, 28, 6);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = pluginOptions.calloutText;
          ctx.textAlign = "center";
          ctx.fillText(text, bx + tw / 2, by + 19);
        } else {
          ctx.font = "800 14px ui-monospace, monospace";
          ctx.fillStyle = pluginOptions.textColor;
          ctx.textAlign = "center";
          ctx.fillText(`${mins} m`, elem.x, elem.y - 12);
        }
      });
      ctx.restore();
    },
  };

  function renderChart(payload) {
    const canvas = document.getElementById("wait-chart");
    if (!canvas || typeof Chart === "undefined") return;

    const points = payload.chart_points || [];
    const scrollEl = document.getElementById("chart-scroll");
    const innerEl = document.getElementById("chart-inner");
    const wasNearRight =
      !scrollEl ||
      !hasScrolledInitial ||
      scrollEl.scrollWidth - scrollEl.scrollLeft - scrollEl.clientWidth < 40;

    if (innerEl && scrollEl) {
      const neededWidth = Math.max(
        scrollEl.clientWidth,
        points.length * rem(MIN_POINT_SPACING_REM) + rem(5)
      );
      innerEl.style.width = `${neededWidth / getRootFontSize()}rem`;
      innerEl.style.minWidth = `${neededWidth / getRootFontSize()}rem`;
    }

    const yellow = payload.thresholds.yellow_minutes;
    const red = payload.thresholds.red_minutes;
    let yMin = 0;
    let yMax = red + 10;
    if (points.length > 0) {
      const minData = points.reduce((m, p) => Math.min(m, p.duration_minutes), Infinity);
      const maxData = points.reduce((m, p) => Math.max(m, p.duration_minutes), -Infinity);
      yMin = Math.max(0, Math.floor(minData - 10));
      yMax = Math.ceil(maxData + 10);
    }

    const statusColors = {
      green: getCssVar("--green"),
      yellow: getCssVar("--yellow"),
      red: getCssVar("--red"),
      idle: getCssVar("--idle-border"),
    };
    const textColor = getCssVar("--text");
    const mutedColor = getCssVar("--text-muted");
    const gridColor = getCssVar("--border");

    const data = {
      labels: points.map((p) => p.llegada_short),
      datasets: [
        {
          label: "Minutos",
          data: points.map((p) => p.duration_minutes),
          borderColor: textColor,
          borderWidth: 3,
          tension: 0,
          fill: false,
          pointBackgroundColor: points.map((p) => statusColors[p.status] || statusColors.green),
          pointBorderColor: points.map((p) => statusColors[p.status] || statusColors.green),
          pointRadius: points.map((p) => (p.is_active ? 8 : 6)),
          pointHoverRadius: 9,
        },
      ],
    };

    const options = {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: { padding: { top: 24, right: 48, bottom: 2, left: 4 } },
      scales: {
        x: {
          display: false,
          offset: true,
          grid: { display: false },
        },
        y: {
          min: yMin,
          max: yMax,
          ticks: {
            stepSize: 15,
            color: mutedColor,
            font: { family: "ui-monospace, monospace", size: 14, weight: "700" },
          },
          grid: { color: gridColor },
          title: {
            display: true,
            text: "Min",
            color: mutedColor,
            font: { size: 14, weight: "700" },
          },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title(items) {
              const idx = items[0].dataIndex;
              const p = points[idx];
              return p ? `${p.display_plate} · ${p.llegada_time}` : "";
            },
            label(item) {
              const p = points[item.dataIndex];
              return p ? `Espera: ${p.duration_label}` : "";
            },
          },
        },
        thresholdLines: {
          yellow,
          red,
          yellowColor: statusColors.yellow,
          redColor: statusColors.red,
          textColor,
          statusColors,
          calloutBg: getCssVar("--yellow-bg"),
          calloutText: getCssVar("--yellow-text"),
          points,
        },
      },
    };

    if (waitChart) {
      waitChart.data = data;
      waitChart.options = options;
      waitChart.resize();
      waitChart.update();
    } else {
      waitChart = new Chart(canvas.getContext("2d"), {
        type: "line",
        data,
        options,
        plugins: [thresholdLinesPlugin],
      });
    }

    if (scrollEl && wasNearRight) {
      scrollEl.scrollLeft = scrollEl.scrollWidth;
      hasScrolledInitial = true;
    }
  }

  function applyPayload(payload) {
    currentPayload = payload;
    lastSyncMs = Date.now();
    if (payload.server_time) {
      const parsed = new Date(payload.server_time).getTime();
      if (!Number.isNaN(parsed)) {
        serverTimeOffsetMs = parsed - Date.now();
      }
    }
    const elapsed = payload.active_stay ? payload.active_stay.elapsed_seconds : null;
    renderHero(payload, elapsed);
    renderTable(payload);
    renderChart(payload);
    updateHeaderClock();
  }

  async function pollDashboard() {
    try {
      const resp = await fetch("/api/dashboard", { cache: "no-store" });
      if (!resp.ok) return;
      const payload = await resp.json();
      applyPayload(payload);
    } catch (_err) {
      // Silent retry on next interval for unattended 24/7 kiosks
    }
  }

  function toDatetimeLocalValue(date) {
    return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}T${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
  }

  function initManualDispatchDialog() {
    const dialog = document.getElementById("manual-dispatch-dialog");
    const openBtn = document.getElementById("open-manual-dispatch");
    const closeBtn = document.getElementById("close-manual-dispatch");
    const cancelBtn = document.getElementById("cancel-manual-dispatch");
    const form = document.getElementById("manual-dispatch-form");
    const errorEl = document.getElementById("manual-dispatch-error");
    const plateInput = document.getElementById("manual-plate");
    const arrivalInput = document.getElementById("manual-arrival");
    const exitInput = document.getElementById("manual-exit");
    if (!dialog || !openBtn || !form) return;

    function hideError() {
      if (!errorEl) return;
      errorEl.textContent = "";
      errorEl.classList.add("hidden");
    }

    function showError(msg) {
      if (!errorEl) return;
      errorEl.textContent = msg;
      errorEl.classList.remove("hidden");
    }

    openBtn.addEventListener("click", function () {
      const now = new Date(Date.now() + serverTimeOffsetMs);
      const localVal = toDatetimeLocalValue(now);
      form.reset();
      hideError();
      if (arrivalInput) arrivalInput.value = localVal;
      if (exitInput) exitInput.value = localVal;
      dialog.showModal();
      if (plateInput) plateInput.focus();
    });

    function closeDialog() {
      dialog.close();
    }
    if (closeBtn) closeBtn.addEventListener("click", closeDialog);
    if (cancelBtn) cancelBtn.addEventListener("click", closeDialog);

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      hideError();
      const payload = {
        patente: plateInput ? plateInput.value : "",
        hora_llegada: arrivalInput ? arrivalInput.value : "",
        hora_salida: exitInput ? exitInput.value : "",
      };
      try {
        const resp = await fetch("/api/dispatch/manual", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error || "No se pudo registrar el despacho.");
          return;
        }
        dialog.close();
        await pollDashboard();
      } catch (_err) {
        showError("Error de conexión al guardar el despacho.");
      }
    });
  }

  initThemeToggle();
  initManualDispatchDialog();
  if (currentPayload) {
    applyPayload(currentPayload);
  }
  pollDashboard();

  setInterval(pollDashboard, POLL_MS);
  setInterval(function () {
    updateHeaderClock();
    if (!currentPayload || !currentPayload.active_stay) return;
    const delta = Math.floor((Date.now() - lastSyncMs) / 1000);
    const liveElapsed = currentPayload.active_stay.elapsed_seconds + Math.max(0, delta);
    renderHero(currentPayload, liveElapsed);
  }, 1000);
})();
