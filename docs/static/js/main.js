// PCGS Project Page — Interactive Turntable Cinema, Tabs, Filters, Lightbox & Copy
(function () {
  "use strict";

  // 1. 360° Turntable Observatory Cinema
  var MOVIES = {
    s1: {
      src: "static/videos/movie_S1_itokawa_turntable.mp4",
      poster: "static/images/poster_S1.jpg",
      wide: false,
      title: "Movie S1 · (25143) Itokawa — Hayabusa AMICA (α = 10°)",
      desc: "Three-panel 360° rotation comparing the Gaskell et al. (2008) SPC reference (left), the watertight PCGS split-0 reconstruction (centre), and signed surface distance within ±3 m (right).",
      pills: [
        { text: "Mean 0.60 m (3-split 0.59 ± 0.02 m)", hi: true },
        { text: "RMSE 1.07 m" },
        { text: "F@1m 0.849" },
        { text: "Vol −0.19% reg." },
        { text: "Watertight ✓" }
      ]
    },
    s2: {
      src: "static/videos/movie_S2_ryugu_turntable.mp4",
      poster: "static/images/poster_S2.jpg",
      wide: false,
      title: "Movie S2 · (162173) Ryugu — Hayabusa2 ONC-T (α = 19°)",
      desc: "Three-panel 360° comparison against the Watanabe et al. (2019) SfM-MVS mission reference. PCGS preserves the equatorial ridge, crater rims, and boulder relief across 50 Box-A views.",
      pills: [
        { text: "Mean 0.62 m (3-split 0.62 ± 0.00 m)", hi: true },
        { text: "RMSE 0.89 m" },
        { text: "F@1m 0.798" },
        { text: "Vol +0.01% reg." },
        { text: "Watertight ✓" }
      ]
    },
    s3: {
      src: "static/videos/movie_S3_bennu_turntable.mp4",
      poster: "static/images/poster_S3.jpg",
      wide: false,
      title: "Movie S3 · (101955) Bennu — OSIRIS-REx MapCam (α = 26°–60°)",
      desc: "Image-independent validation against the OSIRIS-REx OLA v21 laser-altimeter global shape model. Detached Sun-view shadows and the night-side band keep errors tight and zero-centred.",
      pills: [
        { text: "Mean 0.51 m (3-split 0.50 ± 0.01 m)", hi: true },
        { text: "RMSE 0.81 m" },
        { text: "|d| > 3 m: 0.7%" },
        { text: "Vol +0.37% reg." },
        { text: "Watertight ✓" }
      ]
    },
    s4: {
      src: "static/videos/movie_S4_bennu_baselines.mp4",
      poster: "static/images/poster_S4.jpg",
      wide: true,
      title: "Movie S4 · Bennu Four-Method Comparison (OLA vs. PCGS, PGSR, Asteroid-GS†)",
      desc: "Side-by-side 360° comparison under wide solar phase angles (26°–60°). Without terminator protection and photometric shading, PGSR develops holes/outward patches and Asteroid-GS† recedes inwards.",
      pills: [
        { text: "PCGS 0.51 m", hi: true },
        { text: "PGSR 3.57 m (Table 6: 4.06 m)" },
        { text: "Asteroid-GS† 3.36 m (Table 6: 2.85 m)" },
        { text: "All competing GS > 1.2 m" }
      ]
    },
    s5: {
      src: "static/videos/movie_S5_ryugu_multiphase.mp4",
      poster: "static/images/poster_S5.jpg",
      wide: true,
      title: "Movie S5 · Cross-Phase Consistency on Ryugu (α = 7°, 19°, 40°)",
      desc: "Three independent Box-A campaigns acquired weeks to months apart under dramatically different lighting reproduce consistent global topography and boulder relief.",
      pills: [
        { text: "7°: 0.75 m", hi: true },
        { text: "19°: 0.62 m", hi: true },
        { text: "40°: 0.66 m", hi: true },
        { text: "Inter-epoch volume ≤ 0.10%" }
      ]
    }
  };

  var videoEl = document.getElementById("cinema-video");
  var videoBox = document.getElementById("cinema-video-box");
  var titleEl = document.getElementById("cinema-title");
  var descEl = document.getElementById("cinema-desc");
  var pillsEl = document.getElementById("cinema-pills");
  var dlBtn = document.getElementById("cinema-download");

  function loadMovie(key) {
    var m = MOVIES[key];
    if (!m || !videoEl) return;
    if (videoBox) videoBox.classList.toggle("wide-ratio", !!m.wide);
    videoEl.poster = m.poster;
    videoEl.src = m.src;
    videoEl.load();
    var p = videoEl.play();
    if (p && typeof p.catch === "function") p.catch(function () {});
    if (titleEl) titleEl.textContent = m.title;
    if (descEl) descEl.textContent = m.desc;
    if (dlBtn) dlBtn.href = m.src;
    if (pillsEl) {
      pillsEl.innerHTML = "";
      m.pills.forEach(function (item) {
        var span = document.createElement("span");
        span.className = "cinema-pill" + (item.hi ? " highlight" : "");
        span.textContent = item.text;
        pillsEl.appendChild(span);
      });
    }
  }

  document.querySelectorAll(".cinema-tab").forEach(function (tab) {
    tab.addEventListener("click", function () {
      document.querySelectorAll(".cinema-tab").forEach(function (t) {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      loadMovie(tab.getAttribute("data-movie"));
    });
  });

  // 2. Benchmark Table Filter Pills
  var mainWrap = document.getElementById("bench-main-wrap");
  var phaseWrap = document.getElementById("bench-phase-wrap");
  document.querySelectorAll("[data-bench-filter]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll("[data-bench-filter]").forEach(function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      var filter = btn.getAttribute("data-bench-filter");
      if (filter === "phase") {
        if (mainWrap) mainWrap.style.display = "none";
        if (phaseWrap) phaseWrap.style.display = "block";
      } else {
        if (mainWrap) mainWrap.style.display = "block";
        if (phaseWrap) phaseWrap.style.display = "none";
        document.querySelectorAll("#bench-main-table tbody tr").forEach(function (tr) {
          var body = tr.getAttribute("data-body");
          var show = filter === "all" || body === filter;
          tr.classList.toggle("hidden-row", !show);
        });
      }
    });
  });

  // 3. Generic Tab Groups (Figures, Ablations, Terminal Quick Start)
  document.querySelectorAll("[data-tab-group]").forEach(function (groupEl) {
    var groupName = groupEl.getAttribute("data-tab-group");
    var tabs = groupEl.querySelectorAll("[data-tab-target]");
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        var targetId = tab.getAttribute("data-tab-target");
        tabs.forEach(function (t) {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");
        document.querySelectorAll('[data-panel-group="' + groupName + '"]').forEach(function (panel) {
          panel.classList.toggle("active", panel.id === targetId);
        });
      });
    });
  });

  // 4. Copy Buttons (Terminal & BibTeX)
  function copyText(text, onDone) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(onDone, function () { fallbackCopy(text); onDone(); });
    } else {
      fallbackCopy(text);
      onDone();
    }
  }

  function fallbackCopy(text) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(ta);
  }

  document.querySelectorAll("[data-copy-target]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var targetId = btn.getAttribute("data-copy-target");
      var el = document.getElementById(targetId);
      if (!el) return;
      var orig = btn.innerHTML;
      copyText(el.textContent.trim(), function () {
        btn.classList.add("copied");
        btn.textContent = "✓ Copied";
        setTimeout(function () {
          btn.classList.remove("copied");
          btn.innerHTML = orig;
        }, 1600);
      });
    });
  });

  // Dynamic copy button for active terminal tab
  var termCopy = document.getElementById("term-copy-active");
  if (termCopy) {
    termCopy.addEventListener("click", function () {
      var activePanel = document.querySelector('[data-panel-group="quickstart"].active code');
      if (!activePanel) return;
      var orig = termCopy.innerHTML;
      copyText(activePanel.textContent.trim(), function () {
        termCopy.classList.add("copied");
        termCopy.textContent = "✓ Copied";
        setTimeout(function () {
          termCopy.classList.remove("copied");
          termCopy.innerHTML = orig;
        }, 1600);
      });
    });
  }

  // 5. Full-Resolution Figure Lightbox
  var lb = document.getElementById("lightbox");
  var lbImg = document.getElementById("lightbox-img");
  var lbCap = document.getElementById("lightbox-caption");
  var lbClose = document.getElementById("lightbox-close");
  var lastFocus = null;

  function openLightbox(src, alt) {
    if (!lb || !lbImg) return;
    lbImg.src = src;
    lbImg.alt = alt || "";
    if (lbCap) lbCap.textContent = alt || "";
    lb.classList.add("open");
    document.body.style.overflow = "hidden";
    if (lbClose) lbClose.focus();
  }

  function closeLightbox() {
    if (!lb) return;
    if (!lb.classList.contains("open")) return;
    lb.classList.remove("open");
    document.body.style.overflow = "";
    if (lastFocus) lastFocus.focus();
  }

  document.querySelectorAll(".zoom-wrap").forEach(function (wrap) {
    var img = wrap.querySelector("img");
    if (!img) return;
    wrap.setAttribute("tabindex", "0");
    wrap.setAttribute("role", "button");
    wrap.setAttribute("aria-label", "Enlarge figure: " + img.alt);
    function open() {
      lastFocus = wrap;
      openLightbox(img.src, img.getAttribute("data-caption") || img.alt);
    }
    wrap.addEventListener("click", open);
    wrap.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        open();
      }
    });
  });

  if (lbClose) lbClose.addEventListener("click", closeLightbox);
  if (lb) {
    lb.addEventListener("click", function (e) {
      if (e.target === lb) closeLightbox();
    });
  }
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") closeLightbox();
  });

  // 6. Pause control for the autoplaying hero loop; respect reduced-motion preferences
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.querySelectorAll("[data-video-toggle]").forEach(function (btn) {
    var video = document.getElementById(btn.getAttribute("data-video-toggle"));
    if (!video) return;
    function sync() {
      var paused = video.paused;
      btn.classList.toggle("is-paused", paused);
      btn.setAttribute("aria-pressed", paused ? "true" : "false");
      btn.setAttribute("aria-label", paused ? "Play the rotating models" : "Pause the rotating models");
    }
    btn.addEventListener("click", function () {
      if (video.paused) {
        var p = video.play();
        if (p && typeof p.catch === "function") p.catch(function () {});
      } else {
        video.pause();
      }
    });
    video.addEventListener("play", sync);
    video.addEventListener("pause", sync);
    if (reduceMotion) {
      video.removeAttribute("autoplay");
      video.pause();
    }
    sync();
  });
  if (reduceMotion && videoEl) {
    videoEl.removeAttribute("autoplay");
    videoEl.pause();
  }

  // 7. Sticky Navbar Scroll Spy
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-links a[href^='#']"));
  var sections = navLinks.map(function (a) {
    return document.querySelector(a.getAttribute("href"));
  }).filter(Boolean);

  function updateSpy() {
    var pos = window.scrollY + 120;
    var activeIdx = -1;
    for (var i = 0; i < sections.length; i++) {
      if (sections[i].offsetTop <= pos) activeIdx = i;
    }
    navLinks.forEach(function (a, idx) {
      a.classList.toggle("active", idx === activeIdx);
    });
  }

  window.addEventListener("scroll", updateSpy, { passive: true });
  updateSpy();
})();
