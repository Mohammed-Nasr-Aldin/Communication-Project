<a id="top"></a>

<div align="center">

# 📡 FDM & Superheterodyne Lab

[![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![CSS](https://img.shields.io/badge/CSS-663399?style=for-the-badge&logo=css&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)
[![Node.js](https://img.shields.io/badge/Node.js-339933?style=for-the-badge&logo=nodedotjs&logoColor=white)](https://nodejs.org/)
[![GitHub](https://img.shields.io/badge/Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Mohammed-Nasr-Aldin/Communication-Project)

[🔗 Signal chain](#-signal-chain) • [✨ Features](#-features) • [🚀 Getting started](#-getting-started) • [⌨️ Shortcuts](#%EF%B8%8F-shortcuts) • [🛠️ Built with](#%EF%B8%8F-built-with)

</div>

An interactive React lab that shows how [**Frequency Division Multiplexing (FDM)**](https://en.wikipedia.org/wiki/Frequency-division_multiplexing) and a [**superheterodyne receiver**](https://en.wikipedia.org/wiki/Superheterodyne_receiver) work, stage by stage. Change any setting and watch the waveforms and spectra update.

## 🔗 Signal chain

```
Messages → DSB-SC → Adder (FDM) → Channel → RF filter → Mixer + LO → IF filter → Detector → Low-pass → Output
```

<div align="center">

| # | Block | Equation |
|:-:|:--:|:--:|
| 1 | Messages | m<sub>i</sub>(t) = A·cos(2πf<sub>i</sub>t), 0 < t < 5 |
| 2 | DSB-SC | s<sub>i</sub>(t) = m<sub>i</sub>(t)·cos(2πf<sub>ci</sub>t) |
| 3 | Adder (FDM) | x(t) = s<sub>1</sub> + s<sub>2</sub> + s<sub>3</sub> |
| 4 | Channel (optional noise) | r(t) = x(t) + n(t) |
| 5 | RF filter (optional) | \|H\|² = 1 / (1 + ((f − f<sub>c</sub>)/B)<sup>2n</sup>) |
| 6 | Mixer + LO | v(t) = 2·r(t)·cos(2πf<sub>LO</sub>t) |
| 7 | IF filter | pass \|\|f\| − f<sub>IF</sub>\| ≤ W |
| 8 | Detector | d(t) = 2·y(t)·cos(2πf<sub>IF</sub>t + φ) |
| 9 | Low-pass | pass \|f\| ≤ W<sub>LP</sub> |
| 10 | Output | m̂(t) ≈ m(t)·cos φ |

</div>

**Default setup:** three messages (20, 18, 22 Hz) on carriers 200, 400 and 600 Hz, with f<sub>IF</sub> = 100 Hz. With these values the image of CH1 falls on CH2, so you can see the problem and then fix it.

## ✨ Features

- **Signals:** time waveforms and spectra for every block, with zoom, pan, cursors, dB scale, PNG and CSV export
- **Channel selection:** switch between CH1, CH2 and CH3
- **Image Lab:** explore image-frequency interference and sweep f<sub>IF</sub>
- **Filters:** RF, IF and low-pass responses, and the effect of the RF filter order
- **Spectrum Map:** see where each channel moves
- **Radio Dial:** tune the local oscillator like a radio and listen
- **Probe:** compare any two points in the chain
- **Phase:** see the effect of detector phase error
- **Missions:** challenges and a quick quiz
- **Functions:** the math and code behind each processing step
- **Signal doctor:** points out problems and suggests a one-click fix
- **Tools:** guided tour, run animation, presets, snapshots, undo/redo, save/load, share link and command palette
- **Audio:** listen to signals (pitch ×20); click the 🔊 button again to stop

## 🚀 Getting started

You need [Node.js](https://nodejs.org/) installed.

```bash
git clone https://github.com/Mohammed-Nasr-Aldin/Communication-Project.git
cd Communication-Project
npm install
npm start
```

## ⌨️ Shortcuts

<div align="center">

| Key | Action |
|:--:|:--:|
| `1` `2` `3` | Select channel |
| `←` `→` | Previous / next block |
| `Space` | Toggle RF filter |
| `P` | Run / pause |
| `T` | Guided tour |
| `R` | Reset everything |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+K` | Command palette |
| `Esc` | Close windows |
| `Shift` or `Ctrl` + wheel | Zoom a plot |
| Click on a plot | Place cursors A and B |

</div>

## 🛠️ Built with

- [React](https://react.dev/)
- [HTML Canvas](https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API) and [SVG](https://developer.mozilla.org/en-US/docs/Web/SVG) for plots and diagrams
- [Web Audio API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API)
- Custom [FFT](https://en.wikipedia.org/wiki/Fast_Fourier_transform)-based signal processing in JavaScript

<div align="center">

[⬆️ Back to top](#top)

</div>
