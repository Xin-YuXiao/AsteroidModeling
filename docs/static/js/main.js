// PCGS project page: movie selector, tabs and copy button.
(function () {
  "use strict";

  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Movies. Captions follow the panels drawn into each movie (first split of every campaign).
  var MOVIES = {
    s1: {
      src: "static/videos/movie_S1_itokawa_turntable.mp4",
      poster: "static/images/poster_S1.jpg",
      size: [1500, 560],
      caption: "<b>Movie S1.</b> Itokawa (Hayabusa AMICA, <i>&alpha;</i>&nbsp;=&nbsp;10&deg;), first split. " +
        "From left to right, the SPC reference model, the PCGS mesh and the signed distance from PCGS to the " +
        "reference (&plusmn;3&nbsp;m, positive outwards). Mean distance 0.60&nbsp;m, RMSE 1.07&nbsp;m."
    },
    s2: {
      src: "static/videos/movie_S2_ryugu_turntable.mp4",
      poster: "static/images/poster_S2.jpg",
      size: [1500, 560],
      caption: "<b>Movie S2.</b> Ryugu (Hayabusa2 ONC-T, <i>&alpha;</i>&nbsp;=&nbsp;19&deg;), first split. " +
        "From left to right, the SfM-MVS reference model, the PCGS mesh and the signed distance from PCGS to the " +
        "reference (&plusmn;3&nbsp;m, positive outwards). Mean distance 0.62&nbsp;m, RMSE 0.89&nbsp;m."
    },
    s3: {
      src: "static/videos/movie_S3_bennu_turntable.mp4",
      poster: "static/images/poster_S3.jpg",
      size: [1500, 560],
      caption: "<b>Movie S3.</b> Bennu (OSIRIS-REx MapCam, <i>&alpha;</i>&nbsp;=&nbsp;26&deg;&ndash;60&deg;), first split. " +
        "From left to right, the OLA laser-altimeter reference model, the PCGS mesh and the signed distance from " +
        "PCGS to the reference (&plusmn;3&nbsp;m, positive outwards). Mean distance 0.51&nbsp;m, RMSE 0.81&nbsp;m."
    },
    s4: {
      src: "static/videos/movie_S4_bennu_baselines.mp4",
      poster: "static/images/poster_S4.jpg",
      size: [1760, 520],
      caption: "<b>Movie S4.</b> Bennu, first split. From left to right, the OLA reference model, PCGS, PGSR and " +
        "Asteroid-GS with its default camera-ring extent. Mean distances are 0.51&nbsp;m, 3.57&nbsp;m and 3.36&nbsp;m " +
        "for PCGS, PGSR and Asteroid-GS."
    },
    s5: {
      src: "static/videos/movie_S5_ryugu_multiphase.mp4",
      poster: "static/images/poster_S5.jpg",
      size: [1760, 520],
      caption: "<b>Movie S5.</b> Ryugu, first split. From left to right, the SfM-MVS reference model and PCGS meshes " +
        "from image sets taken at <i>&alpha;</i>&nbsp;=&nbsp;7&deg;, 19&deg; and 40&deg;, with mean distances of " +
        "0.75&nbsp;m, 0.62&nbsp;m and 0.66&nbsp;m. The registered volumes of the three meshes agree within 0.10%."
    }
  };

  var video = document.getElementById("movie-video");
  var caption = document.getElementById("movie-caption");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".movie-card"));

  function showMovie(key) {
    var m = MOVIES[key];
    if (!m || !video) return;
    var wasPlaying = !video.paused;
    video.setAttribute("width", m.size[0]);
    video.setAttribute("height", m.size[1]);
    video.poster = m.poster;
    video.src = m.src;
    caption.innerHTML = m.caption;
    cards.forEach(function (c) {
      c.setAttribute("aria-pressed", String(c.getAttribute("data-movie") === key));
    });
    if (wasPlaying || !reduceMotion) {
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
    }
  }

  cards.forEach(function (card) {
    card.addEventListener("click", function () { showMovie(card.getAttribute("data-movie")); });
  });

  // Play the muted movie while it is on screen, unless the reader prefers reduced motion
  // or has paused it.
  if (video && !reduceMotion && "IntersectionObserver" in window) {
    var userPaused = false;
    var autoPausing = false;
    video.addEventListener("pause", function () {
      if (autoPausing) { autoPausing = false; return; }
      userPaused = true;
    });
    video.addEventListener("play", function () { userPaused = false; });
    new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting && video.paused && !userPaused) {
          var p = video.play();
          if (p && p.catch) p.catch(function () {});
        } else if (!e.isIntersecting && !video.paused) {
          autoPausing = true;
          video.pause();
        }
      });
    }, { threshold: 0.4 }).observe(video);
  }

  // Tabs (WAI-ARIA tabs pattern with arrow-key navigation).
  Array.prototype.forEach.call(document.querySelectorAll("[data-tabs]"), function (group) {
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
        var next = null;
        if (e.key === "ArrowRight") next = tabs[(i + 1) % tabs.length];
        else if (e.key === "ArrowLeft") next = tabs[(i - 1 + tabs.length) % tabs.length];
        else if (e.key === "Home") next = tabs[0];
        else if (e.key === "End") next = tabs[tabs.length - 1];
        if (next) { e.preventDefault(); select(next, true); }
      });
    });
  });

  // Copy button for the BibTeX entry.
  Array.prototype.forEach.call(document.querySelectorAll("[data-copy]"), function (btn) {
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
})();
