/**
 * dashboard.js — Client-side helpers for the MDR AI Dashboard.
 * Handles live stat polling, chart refresh, and UI utilities.
 */

"use strict";

// ── Utility: format seconds to human-readable ──────────────────────────────
function fmtDuration(sec) {
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return `${m}m ${r}s`;
  return `${Math.floor(m/60)}h ${m%60}m`;
}

// ── Risk level → Bootstrap colour ─────────────────────────────────────────
function riskColour(level) {
  return { Low:"#10b981", Medium:"#f59e0b", High:"#fd7e14", Critical:"#ef4444" }[level] || "#6c757d";
}

// ── Animate a counter up from 0 to target ──────────────────────────────────
function animateCount(el, target, duration = 800) {
  if (!el) return;
  const start    = performance.now();
  const startVal = parseInt(el.textContent) || 0;
  function step(ts) {
    const pct = Math.min((ts - start) / duration, 1);
    el.textContent = Math.round(startVal + (target - startVal) * pct);
    if (pct < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ── Update all KPI cards from a stats object ───────────────────────────────
function updateKPIs(data) {
  const map = {
    kpiActivePersons: data.active_persons,
    kpiHighRisk:      data.high_risk_count,
    kpiToday:         data.contacts_today,
  };
  for (const [id, val] of Object.entries(map)) {
    const el = document.getElementById(id);
    if (el && val !== undefined) animateCount(el, val);
  }
}

// ── Prepend a row to the contacts table ────────────────────────────────────
function prependContactRow(c) {
  const tbody = document.getElementById("contactsTableBody");
  if (!tbody) return;

  const levelClass = (c.risk_level || "low").toLowerCase();
  const mdrBadge   = c.person_b_is_mdr
    ? `<span class="badge bg-danger">MDR</span>`
    : `<span class="badge bg-secondary">No</span>`;
  const personA = c.person_a_name || c.person_a_id || "Unknown";
  const personB = c.person_b_name || c.person_b_id || "Unknown";
  const distance = Number(c.distance_meters);
  const distanceText = Number.isFinite(distance) ? `${distance.toFixed(2)}m` : "—";

  const tr = document.createElement("tr");
  tr.className = "contact-row";
  tr.innerHTML = `
    <td>${personA}</td>
    <td>${personB}</td>
    <td>${mdrBadge}</td>
    <td>${fmtDuration(c.duration_seconds||0)}</td>
    <td>${distanceText}</td>
    <td>
      <span class="risk-pill risk-pill-${levelClass}">
        ${c.risk_level} <small>${Math.round((c.risk_score||0)*100)}%</small>
      </span>
    </td>
    <td class="text-muted small">${(c.timestamp||"").slice(0,16)}</td>`;

  tbody.prepend(tr);

  // Keep table lean — max 30 rows
  while (tbody.children.length > 30) tbody.removeChild(tbody.lastChild);
}

// ── Sparkline mini-chart (single dataset) ─────────────────────────────────
function makeSparkline(canvasId, data, color) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  new Chart(canvas, {
    type: "line",
    data: {
      labels: data.map((_, i) => i),
      datasets: [{ data, borderColor: color, borderWidth: 1.5,
                   fill: false, pointRadius: 0, tension: 0.4 }]
    },
    options: {
      animation: false,
      scales: { x: { display:false }, y: { display:false } },
      plugins: { legend: { display:false }, tooltip: { enabled:false } },
      responsive: true, maintainAspectRatio: false,
    }
  });
}

// ── Fetch dashboard stats from API ────────────────────────────────────────
async function fetchDashboardStats() {
  try {
    const response = await fetch('/api/v1/stats', {
      method: 'GET',
      headers: {'Content-Type': 'application/json'}
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    
    console.log("✓ Stats loaded:", data);
    updateKPIs(data);
    return data;
  } catch (error) {
    console.error("✗ Failed to load stats:", error);
    // Show placeholder on error
    updateKPIs({
      active_persons: 0,
      high_risk_count: 0,
      contacts_today: 0
    });
  }
}

// ── Fetch recent contacts from API ────────────────────────────────────────
async function fetchRecentContacts() {
  try {
    const response = await fetch('/api/v1/contacts', {
      method: 'GET',
      headers: {'Content-Type': 'application/json'}
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    
    console.log("✓ Contacts loaded:", data);
    
    // Clear existing rows and populate with fresh data
    const tbody = document.getElementById("contactsTableBody");
    if (tbody) {
      tbody.innerHTML = '';
      if (Array.isArray(data.contacts)) {
        data.contacts.forEach(contact => prependContactRow(contact));
      } else if (Array.isArray(data)) {
        data.forEach(contact => prependContactRow(contact));
      }
    }
    return data;
  } catch (error) {
    console.error("✗ Failed to load contacts:", error);
  }
}

// ── Fetch risk chart data from API ────────────────────────────────────────
async function fetchRiskChartData() {
  try {
    const response = await fetch('/api/v1/risk-chart-data', {
      method: 'GET',
      headers: {'Content-Type': 'application/json'}
    });
    
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    
    console.log("✓ Risk chart data loaded");
    
    // Update charts if they exist
    if (data.daily_contacts) {
      makeSparkline("spToday", data.daily_contacts, "#10b981");
    }
    if (data.high_risk_trends) {
      makeSparkline("spHighRisk", data.high_risk_trends, "#f59e0b");
    }
    if (data.active_monitoring) {
      makeSparkline("spActive", data.active_monitoring, "#2563eb");
    }
    
    return data;
  } catch (error) {
    console.error("✗ Failed to load risk chart data:", error);
  }
}

// ── Set up Socket.IO listeners for real-time updates ──────────────────────
function setupSocketIOListeners() {
  if (typeof io === 'undefined') {
    console.warn("Socket.IO not loaded, skipping real-time updates");
    return;
  }
  
  const socket = io();
  
  socket.on('connect', () => {
    console.log("✓ Real-time connection established");
  });
  
  socket.on('stats_updated', (data) => {
    console.log("📊 Stats updated via Socket:", data);
    updateKPIs(data);
  });
  socket.on('stats_update', (data) => {
    console.log("📊 Stats update via Socket:", data);
    updateKPIs(data);
  });
  
  socket.on('new_contact', (contact) => {
    console.log("📞 New contact detected:", contact);
    prependContactRow(contact);
  });
  
  socket.on('alert_triggered', (alert) => {
    console.log("⚠️ Alert triggered:", alert);
    // Optional: Show toast/notification
  });
  
  socket.on('disconnect', () => {
    console.warn("⚠️ Real-time connection lost");
  });
}

// ── Init dashboard: load data and set up real-time updates ────────────────
document.addEventListener("DOMContentLoaded", () => {
  console.log("Dashboard initializing...");
  
  // Load initial data from API
  fetchDashboardStats();
  fetchRecentContacts();
  fetchRiskChartData();
  
  // Set up Socket.IO for real-time updates
  setupSocketIOListeners();
  
  // Refresh stats every 30 seconds
  setInterval(() => {
    console.log("🔄 Refreshing stats...");
    fetchDashboardStats();
  }, 30000);
  
  // Refresh contacts every 60 seconds
  setInterval(() => {
    console.log("🔄 Refreshing contacts...");
    fetchRecentContacts();
  }, 60000);
});
