// PCGS project page: interactive turntable viewer, comparison sliders, tabs, lightbox, copy button.
//
// The turntable viewer draws two panels of a supplementary movie side by side on a canvas, split by a
// draggable divider. Every movie lays its panels out on a fixed grid (measured from the files), so
// any two panels of the same frame can be compared while the asteroid rotates. Dragging the asteroid
// scrubs the movie, which turns the model.
(function () {
  "use strict";

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var each = function (list, fn) { Array.prototype.forEach.call(list, fn); };
  var clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };

  // Panel grids of the supplementary movies (pixels of the MP4 frame).
  var GRID_3 = { x0: 15, pitch: 454, y0: 58, w: 450, h: 444 };   // S1-S3, 1500 x 560; separators at x = 467, 921
  var GRID_4 = { x0: 18, pitch: 432, y0: 56, w: 428, h: 408 };   // S4-S5, 1760 x 520; separators at x = 448, 880, 1312
  var COLORBAR = { x: 1381, y: 62, w: 116, h: 432 };              // S1-S3 colour bar for the distance panel

  var MOVIES = {
    s1: {
      src: "static/videos/movie_S1_itokawa_turntable.mp4", poster: "static/images/poster_S1.jpg",
      grid: GRID_3, colorbar: true,
      panels: [["ref", "Reference (SPC)"], ["pcgs", "PCGS"], ["dist", "Signed distance"]],
      left: "ref", right: "pcgs",
      name: "Itokawa", meta: "Hayabusa AMICA, α = 10°, stereophotoclinometry reference",
      stats: [["Mean |d|", "0.60 m"], ["RMSE", "1.07 m"], ["F@1 m", "0.849"], ["Volume", "−0.19%"]]
    },
    s2: {
      src: "static/videos/movie_S2_ryugu_turntable.mp4", poster: "static/images/poster_S2.jpg",
      grid: GRID_3, colorbar: true,
      panels: [["ref", "Reference (SfM-MVS)"], ["pcgs", "PCGS"], ["dist", "Signed distance"]],
      left: "ref", right: "pcgs",
      name: "Ryugu", meta: "Hayabusa2 ONC-T, α = 19°, SfM-MVS reference",
      stats: [["Mean |d|", "0.62 m"], ["RMSE", "0.89 m"], ["F@1 m", "0.798"], ["Volume", "+0.01%"]]
    },
    s3: {
      src: "static/videos/movie_S3_bennu_turntable.mp4", poster: "static/images/poster_S3.jpg",
      grid: GRID_3, colorbar: true,
      panels: [["ref", "Reference (OLA)"], ["pcgs", "PCGS"], ["dist", "Signed distance"]],
      left: "ref", right: "pcgs",
      name: "Bennu", meta: "OSIRIS-REx MapCam, α = 26–60°, laser-altimeter reference",
      stats: [["Mean |d|", "0.51 m"], ["RMSE", "0.81 m"], ["|d| > 3 m", "0.7%"], ["Volume", "+0.37%"]]
    },
    s4: {
      src: "static/videos/movie_S4_bennu_baselines.mp4", poster: "static/images/poster_S4.jpg",
      grid: GRID_4, colorbar: false,
      panels: [["ref", "Reference (OLA)"], ["pcgs", "PCGS"], ["pgsr", "PGSR"], ["ags", "Asteroid-GS"]],
      left: "pgsr", right: "pcgs",
      name: "Bennu vs. baselines", meta: "OSIRIS-REx MapCam, α = 26–60°, mean distance to the OLA model",
      stats: [["PCGS", "0.51 m"], ["PGSR", "3.57 m"], ["Asteroid-GS", "3.36 m"]]
    },
    s5: {
      src: "static/videos/movie_S5_ryugu_multiphase.mp4", poster: "static/images/poster_S5.jpg",
      grid: GRID_4, colorbar: false,
      panels: [["ref", "Reference (SfM-MVS)"], ["p7", "PCGS, 7°"], ["p19", "PCGS, 19°"], ["p40", "PCGS, 40°"]],
      left: "p7", right: "p40",
      name: "Ryugu at three phase angles", meta: "Hayabusa2 ONC-T image sets at α = 7°, 19° and 40°",
      stats: [["7°", "0.75 m"], ["19°", "0.62 m"], ["40°", "0.66 m"], ["Volumes", "within 0.10%"]]
    }
  };

  // Columns and rows of the paper teaser figure (static/images/teaser.jpg, 1800 x 883).
  var TEASER = {
    src: "static/images/teaser.jpg",
    cols: { held: 60, ref: 409, pcgs: 758, pgsr: 1108, ags: 1457 }, colW: 342,
    rows: { itokawa: [49, 174], ryugu: [229, 328], bennu: [563, 314] },
    labels: { ref: "Reference", pgsr: "PGSR", ags: "Asteroid-GS", held: "Held-out image", pcgs: "PCGS" },
    defaults: { itokawa: "ref", ryugu: "ags", bennu: "pgsr" }
  };

  // ---------------------------------------------------------------------------------------------
  // Stage: a canvas that shows rect `left` of a source left of the divider and rect `right` after it.

  function Stage(el, options) {
    this.el = el;
    this.canvas = el.querySelector(".stage-canvas");
    this.ctx = this.canvas.getContext("2d");
    this.handle = el.querySelector(".stage-handle");
    this.labelL = el.querySelector("[data-label='left']");
    this.labelR = el.querySelector("[data-label='right']");
    this.split = 0.5;
    this.source = null;
    this.rects = null;
    this.left = null;
    this.right = null;
    this.onDragOutside = options && options.onDragOutside;
    this.fill = (options && options.fill) || "#0a0a12";
    this.bind();
    var self = this;
    if ("ResizeObserver" in window) new ResizeObserver(function () { self.resize(); }).observe(el);
    else window.addEventListener("resize", function () { self.resize(); });
    this.resize();
  }

  Stage.prototype.resize = function () {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.round(this.el.clientWidth * dpr);
    var h = Math.round(this.el.clientHeight * dpr);
    if (w && h && (this.canvas.width !== w || this.canvas.height !== h)) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.draw();
  };

  Stage.prototype.set = function (source, rects, left, right, labels) {
    this.source = source;
    this.rects = rects;
    this.left = left;
    this.right = right;
    if (labels) {
      this.labelL.textContent = labels[left];
      this.labelR.textContent = labels[right];
    }
    this.draw();
  };

  Stage.prototype.ready = function () {
    var s = this.source;
    if (!s) return false;
    if (s.tagName === "VIDEO") return s.readyState >= 2;
    return s.complete && s.naturalWidth > 0;
  };

  Stage.prototype.draw = function (fallback) {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height;
    var src = this.ready() ? this.source : fallback;
    if (!W || !H || !src || !this.rects) return;
    var L = this.rects[this.left], R = this.rects[this.right];
    if (!L || !R) return;
    // Fit the panel inside the canvas (letterboxed), centred.
    var s = Math.min(W / L.w, H / L.h);
    var dw = L.w * s, dh = L.h * s, dx = (W - dw) / 2, dy = (H - dh) / 2;
    var cut = Math.round(this.split * W);
    ctx.fillStyle = this.fill;
    ctx.fillRect(0, 0, W, H);
    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, cut, H); ctx.clip();
    ctx.drawImage(src, L.x, L.y, L.w, L.h, dx, dy, dw, dh);
    ctx.restore();
    ctx.save();
    ctx.beginPath(); ctx.rect(cut, 0, W - cut, H); ctx.clip();
    ctx.drawImage(src, R.x, R.y, R.w, R.h, dx, dy, dw, dh);
    ctx.restore();
    this.handle.style.left = (this.split * 100) + "%";
    this.handle.setAttribute("aria-valuenow", String(Math.round(this.split * 100)));
  };

  Stage.prototype.setSplit = function (v) {
    this.split = clamp(v, 0.02, 0.98);
    this.el.classList.toggle("label-left-hidden", this.split < 0.18);
    this.el.classList.toggle("label-right-hidden", this.split > 0.82);
    this.draw();
  };

  Stage.prototype.bind = function () {
    var self = this;
    var mode = null, startX = 0;

    function fraction(e) {
      var r = self.el.getBoundingClientRect();
      return (e.clientX - r.left) / r.width;
    }

    this.el.addEventListener("pointerdown", function (e) {
      if (e.button !== 0) return;
      var onHandle = self.handle.contains(e.target);
      if (onHandle || !self.onDragOutside) {
        mode = "split";
        self.setSplit(fraction(e));
      } else {
        mode = "outside";
        startX = e.clientX;
        self.onDragOutside("start", 0);
      }
      self.el.setPointerCapture(e.pointerId);
      self.el.classList.add("is-dragging");
      e.preventDefault();
    });
    this.el.addEventListener("pointermove", function (e) {
      if (mode === "split") self.setSplit(fraction(e));
      else if (mode === "outside") self.onDragOutside("move", (e.clientX - startX) / self.el.clientWidth);
    });
    function end(e) {
      if (!mode) return;
      if (mode === "outside") self.onDragOutside("end", 0);
      mode = null;
      self.el.classList.remove("is-dragging");
      if (self.el.hasPointerCapture && self.el.hasPointerCapture(e.pointerId)) self.el.releasePointerCapture(e.pointerId);
    }
    this.el.addEventListener("pointerup", end);
    this.el.addEventListener("pointercancel", end);

    this.handle.addEventListener("keydown", function (e) {
      var step = e.shiftKey ? 0.1 : 0.03;
      if (e.key === "ArrowLeft") { e.preventDefault(); self.setSplit(self.split - step); }
      else if (e.key === "ArrowRight") { e.preventDefault(); self.setSplit(self.split + step); }
      else if (e.key === "Home") { e.preventDefault(); self.setSplit(0); }
      else if (e.key === "End") { e.preventDefault(); self.setSplit(1); }
    });
  };

  // Background colour of a source at (x, y). Decoded video frames come out a shade lighter than the
  // posters, so the letterbox fill is matched to whatever is being drawn to avoid a visible seam.
  var probe = document.createElement("canvas");
  probe.width = probe.height = 1;
  var probeCtx = probe.getContext("2d", { willReadFrequently: true });
  function sampleColor(src, x, y) {
    try {
      probeCtx.drawImage(src, x, y, 1, 1, 0, 0, 1, 1);
      var d = probeCtx.getImageData(0, 0, 1, 1).data;
      return "rgb(" + d[0] + "," + d[1] + "," + d[2] + ")";
    } catch (err) {
      return null;
    }
  }

  function fillSelect(select, options, value) {
    select.innerHTML = "";
    options.forEach(function (o) {
      var opt = document.createElement("option");
      opt.value = o[0];
      opt.textContent = o[1];
      if (o[0] === value) opt.selected = true;
      select.appendChild(opt);
    });
  }

  // ---------------------------------------------------------------------------------------------
  // Turntable viewer.

  each(document.querySelectorAll("[data-viewer]"), function (root) {
    var video = root.querySelector("video");
    var stageEl = root.querySelector(".viewer-stage");
    var colorbar = root.querySelector(".stage-colorbar");
    var cbCtx = colorbar.getContext("2d");
    var selL = root.querySelector("select[data-side='left']");
    var selR = root.querySelector("select[data-side='right']");
    var toggle = root.querySelector("[data-action='play']");
    var fields = {};
    each(root.querySelectorAll("[data-field]"), function (f) { fields[f.getAttribute("data-field")] = f; });
    var thumbs = Array.prototype.slice.call(document.querySelectorAll(".thumb[data-movie]"));

    var movie = null, rects = {}, labels = {}, poster = new Image();
    var userPaused = reduceMotion, onScreen = true, dragging = false, resumeTimer = null;
    var seekPending = null, dragStartTime = 0;

    var stage = new Stage(stageEl, {
      onDragOutside: function (phase, dx) {
        if (!video.duration) return;
        if (phase === "start") {
          dragging = true;
          clearTimeout(resumeTimer);
          dragStartTime = video.currentTime;
          video.pause();
          stageEl.classList.add("was-rotated");
        } else if (phase === "move") {
          var d = video.duration;
          // The movies turn 3 degrees per frame and surface features drift left as time runs, so
          // dragging right steps back in time; 0.55 movie-lengths per stage width tracks the cursor.
          seek(((dragStartTime - dx * d * 0.55) % d + d) % d);
        } else {
          dragging = false;
          scheduleResume(1600);
        }
      }
    });

    function seek(t) {
      if (video.seeking) { seekPending = t; return; }
      video.currentTime = t;
    }
    video.addEventListener("seeked", function () {
      if (seekPending !== null) { var t = seekPending; seekPending = null; video.currentTime = t; }
      render();
    });

    function render() {
      stage.draw(poster);
      if (!colorbar.hidden && (stage.ready() || poster.complete)) {
        var src = stage.ready() ? video : poster;
        var c = COLORBAR;
        cbCtx.clearRect(0, 0, colorbar.width, colorbar.height);
        cbCtx.drawImage(src, c.x, c.y, c.w, c.h, 0, 0, colorbar.width, colorbar.height);
      }
    }

    // Redraw on every decoded frame while playing.
    function loop() {
      render();
      if (!video.paused) {
        if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(loop);
        else window.requestAnimationFrame(loop);
      }
    }
    video.addEventListener("play", function () { loop(); syncToggle(); });
    video.addEventListener("pause", syncToggle);
    function matchFill() {
      var src = stage.ready() ? video : poster;
      var r = rects[movie.left];
      var c = r && (src === video || poster.complete) ? sampleColor(src, r.x + 4, r.y + 4) : null;
      if (c) stage.fill = c;
    }
    video.addEventListener("loadeddata", function () { matchFill(); render(); });

    function wantPlay() { return !userPaused && onScreen && !dragging; }
    function update() {
      if (wantPlay()) { var p = video.play(); if (p && p.catch) p.catch(function () {}); }
      else if (!video.paused) video.pause();
    }
    function scheduleResume(ms) {
      clearTimeout(resumeTimer);
      resumeTimer = setTimeout(update, ms);
    }

    function syncToggle() {
      toggle.classList.toggle("is-paused", userPaused);
      toggle.setAttribute("aria-label", userPaused ? "Play rotation" : "Pause rotation");
      toggle.querySelector(".ctrl-text").textContent = userPaused ? "Play" : "Pause";
    }
    toggle.addEventListener("click", function () {
      userPaused = !userPaused;
      syncToggle();
      update();
    });

    function setSides(left, right) {
      stage.set(video, rects, left, right, labels);   // render() falls back to the poster until frames decode
      var showBar = movie.colorbar && (left === "dist" || right === "dist");
      colorbar.hidden = !showBar;
      if (showBar) {
        colorbar.width = COLORBAR.w;
        colorbar.height = COLORBAR.h;
      }
      render();
    }

    function load(key, first) {
      movie = MOVIES[key];
      if (!movie) return;
      var g = movie.grid;
      rects = {}; labels = {};
      movie.panels.forEach(function (p, i) {
        rects[p[0]] = { x: g.x0 + i * g.pitch, y: g.y0, w: g.w, h: g.h };
        labels[p[0]] = p[1];
      });
      fillSelect(selL, movie.panels, movie.left);
      fillSelect(selR, movie.panels, movie.right);

      fields.name.textContent = movie.name;
      fields.meta.textContent = movie.meta;
      fields.stats.innerHTML = "";
      movie.stats.forEach(function (s) {
        var div = document.createElement("div");
        var dt = document.createElement("dt"); dt.textContent = s[0];
        var dd = document.createElement("dd"); dd.textContent = s[1];
        div.appendChild(dt); div.appendChild(dd);
        fields.stats.appendChild(div);
      });
      fields.download.href = movie.src.replace("static/videos/", "https://github.com/Xin-YuXiao/AsteroidModeling/raw/main/supplementary/movies/");

      thumbs.forEach(function (t) {
        var on = t.getAttribute("data-movie") === key;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
      });

      poster = new Image();
      poster.onload = function () { matchFill(); render(); };
      poster.src = movie.poster;
      if (!first) {
        video.src = movie.src;
        video.poster = movie.poster;
        video.load();
      }
      setSides(movie.left, movie.right);
      update();
    }

    selL.addEventListener("change", function () { setSides(selL.value, selR.value); });
    selR.addEventListener("change", function () { setSides(selL.value, selR.value); });

    thumbs.forEach(function (t, i) {
      t.addEventListener("click", function () { load(t.getAttribute("data-movie")); });
      t.addEventListener("keydown", function (e) {
        var j = null;
        if (e.key === "ArrowRight") j = (i + 1) % thumbs.length;
        else if (e.key === "ArrowLeft") j = (i - 1 + thumbs.length) % thumbs.length;
        if (j !== null) { e.preventDefault(); thumbs[j].focus(); load(thumbs[j].getAttribute("data-movie")); }
      });
    });

    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { onScreen = e.isIntersecting; update(); });
      }, { threshold: 0.2 }).observe(stageEl);
    }

    load("s1", true);
    syncToggle();
  });

  // ---------------------------------------------------------------------------------------------
  // Static comparison cards cut from the teaser figure.

  var teaser = null;
  var compareCards = document.querySelectorAll("[data-compare]");
  if (compareCards.length) {
    teaser = new Image();
    teaser.src = TEASER.src;
  }
  each(compareCards, function (card) {
    var key = card.getAttribute("data-compare");
    var row = TEASER.rows[key];
    var rects = {};
    Object.keys(TEASER.cols).forEach(function (c) {
      rects[c] = { x: TEASER.cols[c], y: row[0], w: TEASER.colW, h: row[1] };
    });
    var stage = new Stage(card.querySelector(".stage"), { fill: "#000" });   // the teaser renders sit on pure black
    var select = card.querySelector("select");
    var options = ["ref", "pgsr", "ags", "held"].map(function (k) { return [k, TEASER.labels[k]]; });
    fillSelect(select, options, TEASER.defaults[key]);
    function show() { stage.set(teaser, rects, select.value, "pcgs", TEASER.labels); }
    select.addEventListener("change", show);
    if (teaser.complete) show(); else teaser.addEventListener("load", show);
  });

  // ---------------------------------------------------------------------------------------------
  // Tabs (WAI-ARIA tabs pattern with arrow-key navigation).

  each(document.querySelectorAll("[data-tabs]"), function (group) {
    var tabs = Array.prototype.slice.call(group.querySelectorAll("[role='tab']"));
    function select(tab, focus) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        var panel = document.getElementById(t.getAttribute("aria-controls"));
        if (panel) panel.classList.toggle("is-active", on);
      });
      if (focus) tab.focus();
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () { select(tab, false); });
      tab.addEventListener("keydown", function (e) {
        var target = null;
        if (e.key === "ArrowRight") target = tabs[(i + 1) % tabs.length];
        else if (e.key === "ArrowLeft") target = tabs[(i - 1 + tabs.length) % tabs.length];
        else if (e.key === "Home") target = tabs[0];
        else if (e.key === "End") target = tabs[tabs.length - 1];
        if (target) { e.preventDefault(); select(target, true); }
      });
    });
  });

  // ---------------------------------------------------------------------------------------------
  // Copy button for the BibTeX entry.

  each(document.querySelectorAll("[data-copy]"), function (btn) {
    btn.addEventListener("click", function () {
      var el = document.getElementById(btn.getAttribute("data-copy"));
      if (!el) return;
      var text = el.innerText;
      function done(ok) {
        btn.textContent = ok ? "Copied" : "Copy failed";
        setTimeout(function () { btn.textContent = "Copy"; }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      } else {
        var range = document.createRange();
        range.selectNodeContents(el);
        var sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        var ok = false;
        try { ok = document.execCommand("copy"); } catch (err) { ok = false; }
        sel.removeAllRanges();
        done(ok);
      }
    });
  });

  // ---------------------------------------------------------------------------------------------
  // Lightbox for the paper figures. Without <dialog> support the links open the image instead.

  var box = document.getElementById("lightbox");
  if (box && typeof box.showModal === "function") {
    var boxImg = box.querySelector("img");
    var opener = null;
    each(document.querySelectorAll("a.zoom"), function (link) {
      link.addEventListener("click", function (e) {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
        e.preventDefault();
        var img = link.querySelector("img");
        opener = link;
        boxImg.src = link.getAttribute("href");
        boxImg.alt = img ? img.alt : "";
        box.showModal();
      });
    });
    box.addEventListener("click", function () { box.close(); });
    box.addEventListener("close", function () {
      boxImg.src = "data:,";
      if (opener) opener.focus({ preventScroll: true });
    });
  }
})();
