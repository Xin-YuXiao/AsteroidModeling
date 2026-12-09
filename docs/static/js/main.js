// PCGS project page: movie viewer, tabs, table filter, figure viewer, copy buttons, navigation.
(function () {
  "use strict";

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var narrowQuery = window.matchMedia ? window.matchMedia("(max-width: 640px)") : null;

  // ------------------------------------------------------------------
  // 1. 360° turntable movies
  // ------------------------------------------------------------------
  // Panel boundaries are measured in source pixels from the rendered movies.
  // contentH is the row where the movie's own caption bar starts; single-panel
  // views crop that bar away and keep the panel label at the top.
  var FPS = 24;
  var LAYOUT_3 = {
    w: 1500, h: 560, contentH: 504,
    x: [[0, 467], [467, 921], [921, 1500]]
  };
  var LAYOUT_4 = {
    w: 1760, h: 520, contentH: 466,
    x: [[0, 448], [448, 880], [880, 1312], [1312, 1760]]
  };

  var MOVIES = {
    s1: {
      src: "static/videos/movie_S1_itokawa_turntable.mp4",
      poster: "static/images/poster_S1.jpg",
      layout: LAYOUT_3,
      panels: ["Reference", "PCGS", "Signed distance"],
      title: "Movie S1: (25143) Itokawa, Hayabusa AMICA, α = 10°",
      desc: "Three-panel 360° rotation comparing the Gaskell et al. (2008) SPC reference (left), the watertight PCGS split-0 reconstruction (centre), and signed surface distance within ±3 m (right).",
      metrics: [
        { k: "Mean distance", v: "0.60 m", note: "three-split 0.59 ± 0.02 m", ours: true },
        { k: "RMSE", v: "1.07 m" },
        { k: "F-score at 1 m", v: "0.849" },
        { k: "Registered volume error", v: "−0.19%" },
        { k: "Watertight", v: "Yes" }
      ]
    },
    s2: {
      src: "static/videos/movie_S2_ryugu_turntable.mp4",
      poster: "static/images/poster_S2.jpg",
      layout: LAYOUT_3,
      panels: ["Reference", "PCGS", "Signed distance"],
      title: "Movie S2: (162173) Ryugu, Hayabusa2 ONC-T, α = 19°",
      desc: "Three-panel 360° comparison against the Watanabe et al. (2019) SfM-MVS mission reference. PCGS preserves the equatorial ridge, crater rims, and boulder relief across 50 Box-A views.",
      metrics: [
        { k: "Mean distance", v: "0.62 m", note: "three-split 0.62 ± 0.00 m", ours: true },
        { k: "RMSE", v: "0.89 m" },
        { k: "F-score at 1 m", v: "0.798" },
        { k: "Registered volume error", v: "+0.01%" },
        { k: "Watertight", v: "Yes" }
      ]
    },
    s3: {
      src: "static/videos/movie_S3_bennu_turntable.mp4",
      poster: "static/images/poster_S3.jpg",
      layout: LAYOUT_3,
      panels: ["Reference", "PCGS", "Signed distance"],
      title: "Movie S3: (101955) Bennu, OSIRIS-REx MapCam, α = 26°–60°",
      desc: "Image-independent validation against the OSIRIS-REx OLA v21 laser-altimeter global shape model. Detached Sun-view shadows and the night-side band keep errors tight and zero-centred.",
      metrics: [
        { k: "Mean distance", v: "0.51 m", note: "three-split 0.50 ± 0.01 m", ours: true },
        { k: "RMSE", v: "0.81 m" },
        { k: "Vertices with |d| > 3 m", v: "0.7%" },
        { k: "Registered volume error", v: "+0.37%" },
        { k: "Watertight", v: "Yes" }
      ]
    },
    s4: {
      src: "static/videos/movie_S4_bennu_baselines.mp4",
      poster: "static/images/poster_S4.jpg",
      layout: LAYOUT_4,
      panels: ["Reference", "PCGS", "PGSR", "Asteroid-GS†"],
      title: "Movie S4: Bennu, OLA reference vs. PCGS, PGSR and Asteroid-GS†",
      desc: "Side-by-side 360° comparison under wide solar phase angles (26°–60°). Without terminator protection and photometric shading, PGSR develops holes and outward patches, and Asteroid-GS† recedes inwards.",
      metrics: [
        { k: "PCGS mean distance", v: "0.51 m", ours: true },
        { k: "PGSR mean distance", v: "3.57 m", note: "Table 6: 4.06 m" },
        { k: "Asteroid-GS† mean distance", v: "3.36 m", note: "Table 6: 2.85 m" }
      ],
      note: "All competing Gaussian-splatting baselines exceed 1.2 m mean distance on Bennu (Table 4)."
    },
    s5: {
      src: "static/videos/movie_S5_ryugu_multiphase.mp4",
      poster: "static/images/poster_S5.jpg",
      layout: LAYOUT_4,
      panels: ["Reference", "7°", "19°", "40°"],
      title: "Movie S5: cross-phase consistency on Ryugu, α = 7°, 19° and 40°",
      desc: "Three independent Box-A campaigns, acquired weeks to months apart under different illumination, reproduce consistent global topography and boulder relief.",
      metrics: [
        { k: "Mean distance at 7°", v: "0.75 m", ours: true },
        { k: "Mean distance at 19°", v: "0.62 m", ours: true },
        { k: "Mean distance at 40°", v: "0.66 m", ours: true },
        { k: "Registered volume agreement", v: "≤ 0.10%" }
      ]
    }
  };

  var video = document.getElementById("movie-video");
  var frame = document.getElementById("movie-frame");
  var stage = document.getElementById("movie-panel");
  var playBtn = document.getElementById("movie-play");
  var prevBtn = document.getElementById("movie-prev");
  var nextBtn = document.getElementById("movie-next");
  var scrub = document.getElementById("movie-scrub");
  var timeEl = document.getElementById("movie-time");
  var speedGroup = document.getElementById("movie-speed");
  var fsBtn = document.getElementById("movie-fs");
  var dlLink = document.getElementById("movie-download");
  var viewGroup = document.getElementById("movie-views");
  var titleEl = document.getElementById("movie-title");
  var descEl = document.getElementById("movie-desc");
  var metricsEl = document.getElementById("movie-metrics");
  var noteEl = document.getElementById("movie-note");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".movie-card"));

  if (video && frame) {
    var current = "s1";
    var wantPlay = !reduceMotion;   // what the reader asked for
    var inView = false;             // whether the stage is on screen
    var speed = 1;
    var view = narrowQuery && narrowQuery.matches ? 1 : -1;  // -1 = all panels
    var viewChosen = false;
    var rafId = 0;

    // The custom transport replaces the native bar, which would cover the
    // scale bar and caption strip rendered into the movies.
    video.controls = false;
    video.removeAttribute("controls");
    video.muted = true;

    var duration = function () {
      return isFinite(video.duration) && video.duration > 0 ? video.duration : 5;
    };
    var frameCount = function () {
      return Math.max(1, Math.round(duration() * FPS));
    };

    function applyView() {
      var m = MOVIES[current];
      var L = m.layout;
      if (view >= L.x.length) view = 1;
      if (view < 0) {
        frame.style.setProperty("--frame-ar", L.w + " / " + L.h);
        frame.style.setProperty("--frame-ar-n", (L.w / L.h).toFixed(4));
        frame.style.setProperty("--video-w", "100%");
        frame.style.setProperty("--video-h", "100%");
        frame.style.setProperty("--video-x", "0%");
      } else {
        // Step 2 px inside interior panel edges so the separator lines drawn
        // into the movie do not show at the crop border.
        var x0 = L.x[view][0] === 0 ? 0 : L.x[view][0] + 2;
        var x1 = L.x[view][1] === L.w ? L.w : L.x[view][1] - 2;
        var pw = x1 - x0;
        frame.style.setProperty("--frame-ar", pw + " / " + L.contentH);
        frame.style.setProperty("--frame-ar-n", (pw / L.contentH).toFixed(4));
        frame.style.setProperty("--video-w", (L.w / pw * 100).toFixed(4) + "%");
        frame.style.setProperty("--video-h", (L.h / L.contentH * 100).toFixed(4) + "%");
        frame.style.setProperty("--video-x", (-x0 / pw * 100).toFixed(4) + "%");
      }
      if (viewGroup) {
        Array.prototype.forEach.call(viewGroup.querySelectorAll("button"), function (b) {
          b.setAttribute("aria-pressed", String(Number(b.getAttribute("data-view")) === view));
        });
      }
    }

    function buildViewButtons() {
      if (!viewGroup) return;
      var m = MOVIES[current];
      viewGroup.innerHTML = "";
      var labels = [{ i: -1, t: "All panels" }].concat(m.panels.map(function (t, i) { return { i: i, t: t }; }));
      labels.forEach(function (item) {
        var b = document.createElement("button");
        b.type = "button";
        b.textContent = item.t;
        b.setAttribute("data-view", String(item.i));
        b.addEventListener("click", function () {
          view = item.i;
          viewChosen = true;
          applyView();
        });
        viewGroup.appendChild(b);
      });
    }

    function renderInfo() {
      var m = MOVIES[current];
      if (titleEl) titleEl.textContent = m.title;
      if (descEl) descEl.textContent = m.desc;
      if (!metricsEl) return;
      metricsEl.innerHTML = "";
      m.metrics.forEach(function (item) {
        var dt = document.createElement("dt");
        dt.textContent = item.k;
        var dd = document.createElement("dd");
        if (item.ours) dd.className = "is-ours";
        dd.appendChild(document.createTextNode(item.v));
        if (item.note) {
          var small = document.createElement("small");
          small.textContent = item.note;
          dd.appendChild(document.createTextNode(" "));
          dd.appendChild(small);
        }
        metricsEl.appendChild(dt);
        metricsEl.appendChild(dd);
      });
      if (noteEl) {
        noteEl.textContent = m.note || "";
        noteEl.hidden = !m.note;
      }
    }

    function syncPlayUi() {
      var paused = video.paused;
      playBtn.classList.toggle("is-paused", paused);
      playBtn.setAttribute("aria-label", paused ? "Play" : "Pause");
      frame.classList.toggle("is-paused", paused);
    }

    function syncTime() {
      var d = duration();
      var t = video.currentTime % d;
      var n = frameCount();
      var f = Math.min(n, Math.round(t / d * n));
      scrub.max = String(n);
      scrub.value = String(f);
      scrub.style.setProperty("--fill", (f / n * 100).toFixed(2) + "%");
      scrub.setAttribute("aria-valuetext", "Frame " + f + " of " + n);
      timeEl.textContent = t.toFixed(1) + " / " + d.toFixed(1) + " s";
    }

    function tick() {
      syncTime();
      rafId = video.paused ? 0 : window.requestAnimationFrame(tick);
    }

    function startPlayback() {
      var p = video.play();
      if (p && typeof p.catch === "function") {
        p.catch(function () { syncPlayUi(); });
      }
    }

    function updatePlayback() {
      if (wantPlay && inView) {
        if (video.paused) startPlayback();
      } else if (!video.paused) {
        video.pause();
      }
    }

    function loadMovie(key) {
      var m = MOVIES[key];
      if (!m) return;
      current = key;
      video.poster = m.poster;
      video.src = m.src;
      video.defaultPlaybackRate = speed;
      video.load();
      video.playbackRate = speed;
      dlLink.href = m.src;
      buildViewButtons();
      applyView();
      renderInfo();
      syncTime();
      updatePlayback();
      if (stage) {
        stage.setAttribute("aria-labelledby", "movie-tab-" + key);
      }
    }

    function selectCard(card, focus) {
      cards.forEach(function (c) {
        var on = c === card;
        c.setAttribute("aria-selected", String(on));
        c.tabIndex = on ? 0 : -1;
      });
      if (focus) card.focus();
      loadMovie(card.getAttribute("data-movie"));
    }

    function step(delta) {
      wantPlay = false;
      video.pause();
      var d = duration();
      var t = (video.currentTime + delta / FPS) % d;
      if (t < 0) t += d;
      video.currentTime = t;
      syncTime();
    }

    function togglePlay() {
      wantPlay = video.paused;
      if (wantPlay) startPlayback(); else video.pause();
    }

    cards.forEach(function (card, i) {
      card.tabIndex = card.getAttribute("aria-selected") === "true" ? 0 : -1;
      card.addEventListener("click", function () { selectCard(card, false); });
      card.addEventListener("keydown", function (e) {
        var j = -1;
        if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % cards.length;
        else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + cards.length) % cards.length;
        else if (e.key === "Home") j = 0;
        else if (e.key === "End") j = cards.length - 1;
        if (j >= 0) {
          e.preventDefault();
          selectCard(cards[j], true);
        }
      });
    });

    playBtn.addEventListener("click", togglePlay);
    prevBtn.addEventListener("click", function () { step(-1); });
    nextBtn.addEventListener("click", function () { step(1); });

    frame.tabIndex = 0;
    frame.setAttribute("role", "button");
    frame.setAttribute("aria-label", "Play or pause the movie. Left and right arrow keys step one frame.");
    frame.addEventListener("click", togglePlay);
    frame.addEventListener("keydown", function (e) {
      if (e.key === " " || e.key === "Enter" || e.key === "k") {
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        step(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        step(1);
      }
    });

    scrub.addEventListener("input", function () {
      var n = frameCount();
      video.currentTime = Math.min(duration() - 0.001, Number(scrub.value) / n * duration());
      syncTime();
    });

    Array.prototype.forEach.call(speedGroup.querySelectorAll("button"), function (b) {
      b.addEventListener("click", function () {
        speed = Number(b.getAttribute("data-speed"));
        video.defaultPlaybackRate = speed;
        video.playbackRate = speed;
        Array.prototype.forEach.call(speedGroup.querySelectorAll("button"), function (o) {
          o.setAttribute("aria-pressed", String(o === b));
        });
      });
    });

    fsBtn.addEventListener("click", function () {
      if (video.requestFullscreen) {
        video.requestFullscreen().catch(function () {});
      } else if (video.webkitEnterFullscreen) {
        video.webkitEnterFullscreen();
      }
    });
    document.addEventListener("fullscreenchange", function () {
      // Native controls are useful in full screen, where nothing is covered.
      video.controls = document.fullscreenElement === video;
    });

    video.addEventListener("play", function () {
      syncPlayUi();
      if (!rafId) rafId = window.requestAnimationFrame(tick);
    });
    video.addEventListener("pause", function () {
      syncPlayUi();
      syncTime();
    });
    video.addEventListener("loadedmetadata", syncTime);
    video.addEventListener("seeked", syncTime);

    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        inView = entries[0].isIntersecting;
        updatePlayback();
      }, { threshold: 0.2 }).observe(frame);
    } else {
      inView = true;
    }

    if (narrowQuery) {
      var onNarrow = function () {
        if (viewChosen) return;
        view = narrowQuery.matches ? 1 : -1;
        applyView();
      };
      if (narrowQuery.addEventListener) narrowQuery.addEventListener("change", onNarrow);
      else if (narrowQuery.addListener) narrowQuery.addListener(onNarrow);
    }

    buildViewButtons();
    applyView();
    syncPlayUi();
    syncTime();
    updatePlayback();
  }

  // ------------------------------------------------------------------
  // 2. Benchmark table filter
  // ------------------------------------------------------------------
  var mainWrap = document.getElementById("bench-main-wrap");
  var phaseWrap = document.getElementById("bench-phase-wrap");
  var filterBtns = document.querySelectorAll("[data-bench-filter]");
  Array.prototype.forEach.call(filterBtns, function (btn) {
    btn.addEventListener("click", function () {
      Array.prototype.forEach.call(filterBtns, function (b) {
        var on = b === btn;
        b.classList.toggle("active", on);
        b.setAttribute("aria-pressed", String(on));
      });
      var filter = btn.getAttribute("data-bench-filter");
      var phase = filter === "phase";
      if (mainWrap) mainWrap.style.display = phase ? "none" : "block";
      if (phaseWrap) phaseWrap.style.display = phase ? "block" : "none";
      if (!phase) {
        document.querySelectorAll("#bench-main-table tbody tr").forEach(function (tr) {
          var body = tr.getAttribute("data-body");
          tr.classList.toggle("hidden-row", !(filter === "all" || body === filter));
        });
      }
    });
  });

  // ------------------------------------------------------------------
  // 3. Tab groups (figures, ablations, quick start)
  // ------------------------------------------------------------------
  var tabSeq = 0;
  document.querySelectorAll("[data-tab-group]").forEach(function (groupEl) {
    var groupName = groupEl.getAttribute("data-tab-group");
    var tabs = Array.prototype.slice.call(groupEl.querySelectorAll("[data-tab-target]"));

    function activate(tab, focus) {
      var targetId = tab.getAttribute("data-tab-target");
      tabs.forEach(function (t) {
        var on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
      });
      document.querySelectorAll('[data-panel-group="' + groupName + '"]').forEach(function (panel) {
        panel.classList.toggle("active", panel.id === targetId);
      });
      if (focus) tab.focus();
    }

    tabs.forEach(function (tab, i) {
      if (!tab.id) tab.id = "tab-" + groupName + "-" + (++tabSeq);
      var panel = document.getElementById(tab.getAttribute("data-tab-target"));
      tab.setAttribute("aria-controls", panel ? panel.id : "");
      if (panel) {
        panel.setAttribute("role", "tabpanel");
        panel.setAttribute("aria-labelledby", tab.id);
      }
      tab.tabIndex = tab.classList.contains("active") ? 0 : -1;
      tab.addEventListener("click", function () { activate(tab, false); });
      tab.addEventListener("keydown", function (e) {
        var j = -1;
        if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
        else if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") j = 0;
        else if (e.key === "End") j = tabs.length - 1;
        if (j >= 0) {
          e.preventDefault();
          activate(tabs[j], true);
        }
      });
    });
  });

  // ------------------------------------------------------------------
  // 4. Copy buttons
  // ------------------------------------------------------------------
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

  function copyText(text, onDone) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(onDone, function () { fallbackCopy(text); onDone(); });
    } else {
      fallbackCopy(text);
      onDone();
    }
  }

  function flashCopied(btn) {
    var orig = btn.textContent;
    btn.classList.add("copied");
    btn.textContent = "Copied";
    setTimeout(function () {
      btn.classList.remove("copied");
      btn.textContent = orig;
    }, 1600);
  }

  document.querySelectorAll("[data-copy-target]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var el = document.getElementById(btn.getAttribute("data-copy-target"));
      if (el) copyText(el.textContent.trim(), function () { flashCopied(btn); });
    });
  });

  var termCopy = document.getElementById("term-copy-active");
  if (termCopy) {
    termCopy.addEventListener("click", function () {
      var code = document.querySelector('[data-panel-group="quickstart"].active code');
      if (code) copyText(code.textContent.trim(), function () { flashCopied(termCopy); });
    });
  }

  // ------------------------------------------------------------------
  // 5. Full-resolution figure viewer
  // ------------------------------------------------------------------
  var lb = document.getElementById("lightbox");
  var lbImg = document.getElementById("lightbox-img");
  var lbCap = document.getElementById("lightbox-caption");
  var lbClose = document.getElementById("lightbox-close");
  var lastFocus = null;

  function openLightbox(src, caption) {
    if (!lb || !lbImg) return;
    lastFocus = document.activeElement;
    lbImg.src = src;
    lbImg.alt = caption || "";
    if (lbCap) lbCap.textContent = caption || "";
    lb.classList.add("open");
    document.body.style.overflow = "hidden";
    if (lbClose) lbClose.focus();
  }

  function closeLightbox() {
    if (!lb || !lb.classList.contains("open")) return;
    lb.classList.remove("open");
    document.body.style.overflow = "";
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }

  document.querySelectorAll(".zoom-wrap").forEach(function (wrap) {
    var img = wrap.querySelector("img");
    if (!img) return;
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "button");
    wrap.setAttribute("aria-label", "Enlarge figure: " + (img.getAttribute("alt") || ""));
    var open = function () { openLightbox(img.src, img.getAttribute("data-caption") || img.alt); };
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
      if (e.target === lb || e.target.classList.contains("lightbox-inner")) closeLightbox();
    });
  }
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      closeLightbox();
      closeMenu();
    } else if (e.key === "Tab" && lb && lb.classList.contains("open")) {
      // The close button is the only control in the viewer.
      e.preventDefault();
      if (lbClose) lbClose.focus();
    }
  });

  // ------------------------------------------------------------------
  // 6. Navigation: small-screen menu and current-section highlight
  // ------------------------------------------------------------------
  var navToggle = document.getElementById("nav-toggle");
  var navLinksEl = document.getElementById("nav-links");

  function closeMenu() {
    if (!navToggle || !navLinksEl) return;
    navLinksEl.classList.remove("open");
    navToggle.setAttribute("aria-expanded", "false");
    navToggle.setAttribute("aria-label", "Open section menu");
  }

  if (navToggle && navLinksEl) {
    navToggle.addEventListener("click", function () {
      var open = !navLinksEl.classList.contains("open");
      navLinksEl.classList.toggle("open", open);
      navToggle.setAttribute("aria-expanded", String(open));
      navToggle.setAttribute("aria-label", open ? "Close section menu" : "Open section menu");
    });
    navLinksEl.addEventListener("click", function (e) {
      if (e.target.closest("a")) closeMenu();
    });
    document.addEventListener("click", function (e) {
      if (!e.target.closest(".site-nav")) closeMenu();
    });
  }

  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-links a[href^='#']"));
  var sections = navLinks.map(function (a) {
    return document.querySelector(a.getAttribute("href"));
  });

  function updateSpy() {
    var pos = window.scrollY + 120;
    var activeIdx = 0;
    sections.forEach(function (sec, i) {
      if (sec && sec.offsetTop <= pos) activeIdx = i;
    });
    navLinks.forEach(function (a, i) {
      var on = i === activeIdx;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
  }

  window.addEventListener("scroll", updateSpy, { passive: true });
  updateSpy();
})();
