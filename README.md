# FBCE_FlowViz

Measurement tools for **flow boiling images near critical heat flux (CHF)** from the NASA Flow
Boiling and Condensation Experiment (FBCE) onboard the International Space Station. The fluid is
nPFH (n-perfluorohexane) in a rectangular channel 5.0 mm high, heated on one or two walls,
in microgravity.

| Tool | Input | Output | Applies to |
|---|---|---|---|
| Vapor layer thickness | one side-view frame and the reference frame of the run | thickness along each heated wall, mm | subcooled inlet |
| Interfacial wave speed | a high-speed sequence | speed in m/s, or a rejection | subcooled and saturated inlet |
| Closeness to CHF | a frame of a steady step and the reference frame of the run | q″/q″<sub>last</sub> | subcooled and saturated inlet, fitted separately |
| Wave speed power law | mass velocity, Jakob number, heating configuration | speed in m/s | subcooled inlet |

The *reference frame* is the frame of the lowest heat flux step of the same run, with little or
no vapor. q″<sub>last</sub> is the heat flux of the last steady step before CHF.

This repository ships the code, one trained network and the fitted coefficients. **It does not
contain experimental images or data.** A generator of synthetic sequences is included, so the
wave speed tool can be tried without them.

---

## Install and try

```bash
pip install -r requirements.txt
python examples/run_synthetic.py        # synthetic input, no images needed, about a minute on a CPU
python -m unittest                      # tests, also on synthetic input
```

PyTorch and segmentation-models-pytorch are needed for the thickness only.

Frames must be in the stored format of the FBCE camera: 8-bit grayscale, 2040 by 164 pixels, flow
from left to right, heated walls along the upper and lower edge of the bright band. The first
1950 columns are analyzed. `upper` and `lower` are positions in the image and have no meaning with
respect to gravity.

---

## The tools

### Vapor layer thickness

```bash
python measure.py thickness step.tiff --reference reference.tiff --heated both --columns out.csv
```

```python
from fbce_flowviz import ThicknessModel, load_frame

model = ThicknessModel()
r = model.measure(load_frame("step.tiff"), load_frame("reference.tiff"), heated="both")
r.mean_mm["upper"]        # mean thickness on the upper wall, mm
r.thickness_mm["upper"]   # thickness in each column, NaN where the two layers are joined
r.joined_share            # share of the columns in which the two layers are joined
```

A segmentation network (U-Net with a 34-layer residual encoder) assigns each pixel between the walls
to liquid, vapor layer or joined region. The edge is the far side of the vapor attached to the wall.
The thickness is the distance from the wall to this edge, and it is zero where no vapor is attached
to the wall.

With double-sided heating, no thickness is defined where the layers of the two walls are joined, so
the mean describes only the columns in which they are apart. The joined columns change from step to
step. To compare steps of a run, use `mean_on_common_columns`, which averages over the columns that
have a thickness in all of them.

With single-sided heating there is one vapor layer and nothing to join. Every illuminated column has a
thickness, at most the distance between the two walls, and the mean is taken over all of them. This
includes the columns in which the layer reaches the unheated wall. The joined share has no meaning
here and is given as 0.

### Interfacial wave speed

```bash
python measure.py wave-speed folder_with_frames --heated upper --reference ref1.tiff ref2.tiff --fps 2000
```

```python
from fbce_flowviz import measure_wave_speed, synthetic_sequence

s = synthetic_sequence("patches", speed=1.5, spacing=8.0, frames=200, seed=2)
r = measure_wave_speed(s.frames, s.heated, s.reference, frame_rate=2000)
r.accepted, r.speed, s.true_speed
```

File names must end in the frame number. The grey level along four lines near each heated wall is
followed in time by cross-correlation in 14 windows, and the speed is the median. The sequence is
accepted only if its traveling pattern can be told from randomized versions of the same record, the
displacement per frame is less than half the spacing of the features, and the speed agrees within
20% with a second estimate from the two-dimensional Fourier transform. The speed must also point along
the flow, and successive frames must be more alike than frames in random order. `r.tests` shows which
test failed. **A rejected sequence has no measured speed.** At least 30 successive frames are needed,
and 200 or more are better. The reference may be up to four frames of the lowest heat flux steps.
Without it the temporal median of the sequence is used.

`fbce_flowviz/synthetic.py` draws sequences of known speed: chains of wetting fronts, vapor patches
that grow and merge, wave packets that change shape, and four patterns that do not travel. These
frames were made to test the wave speed only. They do not look enough like real frames for the
segmentation network or the closeness estimate to give a meaningful result on them.

### Closeness to CHF

```bash
python measure.py closeness step.tiff --reference reference.tiff --inlet subcooled
```

```python
from fbce_flowviz import closeness_from_conditions, closeness_from_frame, load_frame

closeness_from_frame(load_frame("step.tiff"), load_frame("reference.tiff"), inlet="subcooled")
closeness_from_conditions(q=15.0, G=800.0, P_in=130.0, double_sided=True, subcooling=10.0)
```

The first function takes nineteen statistics of the intensity, its gradient and its texture, refers
each to the reference frame of the same run, and applies a linear regression with a ridge penalty.
The second uses no image. It divides the measured wall heat flux (W/cm², mean of the heated walls)
by a q″<sub>last</sub> fitted to the mass velocity (kg/m²s), the inlet pressure (kPa), the inlet
subcooling (K) or inlet quality, and the heating configuration.

### Wave speed power law

```bash
python measure.py power-law --G 800 --Ja 0.13 --heating double
```

c = 0.00977 G<sup>0.750</sup> (1 + Ja)<sup>-1.739</sup>, multiplied by 1.353 for double-sided heating

c is in m/s and G in kg/m²s. Ja = c<sub>p,f</sub> (T<sub>sat</sub> - T<sub>in</sub>) / h<sub>fg</sub>,
with T<sub>sat</sub>, the specific heat of saturated liquid and the latent heat at the inlet pressure.
The fit used REFPROP 10.0. Range of the fit: G from 200 to 3200 kg/m²s and Ja from 0.04 to 0.55.

---

## Accuracy

**Thickness**, against edges traced by hand in 44 frames, each read by networks that had not seen its run:

| | |
|---|---|
| Median edge error, every frame | 0.6 to 1.5 px (0.03 to 0.08 mm) |
| 90th percentile of the edge error | below 10 px in all frames but two, both with single-sided heating (10.1 px and 15.7 px) |
| Double-sided frames with both edge errors within 2 and 10 px and at most 10% of the traced columns joined | 20 of 26 |
| Difference in mean thickness, each over its own columns | median 0.00 to 0.16 mm, depending on the set of frames |
| Difference in mean thickness, common columns | 0.00 to 0.11 mm |
| Second trace of the same frame against the first | median 0.8 to 1.6 px |

The network edge is therefore as close to a trace as a second trace is. The extent of a joined
stretch is the least certain part of the reading: its start was within 1 mm of the trace in five of
nine cases and 1.6 to 16.5 mm away in the other four.

**Wave speed**, on synthetic sequences of known speed from 0.1 to 6.5 m/s:

| | |
|---|---|
| Accepted, with traveling features | 1137 of 1280 |
| Accepted, without traveling features | 1 of 240 |
| Median signed error, by kind of sequence | -0.3% to +0.7% |
| 90% of the errors, by kind of sequence | within 0.1% to 4.3% |

These numbers include sequences made from measured frames displaced at a known speed, which are not
part of this repository. The check does not show that the features followed in real sequences are
interfacial waves.

**Closeness to CHF**, with each run left out of the fit in turn. The typical error is the median
over the runs of the median error of a run, in percent of q″<sub>last</sub>:

| Inlet | Estimate | Typical error | Runs within 10% |
|---|---|---|---|
| Subcooled | from the image | 8.4% | 17 of 32 |
| Subcooled | from heat flux and operating conditions | 7.6% | 22 of 32 |
| Subcooled | a constant | 23.3% | 0 of 32 |
| Saturated | from the image | 18.0% | 1 of 30 |
| Saturated | from heat flux and operating conditions | 4.7% | 26 of 30 |
| Saturated | a constant | 23.2% | 0 of 30 |

For steps at or above 0.8 q″<sub>last</sub> the typical error of the image estimate rises to 12.1%
with subcooled inlet and 32.6% with saturated inlet.

**Power law**, with each of the 31 runs left out in turn: median error 11.5%, and 24 of the 31 runs
within a factor of 1.28.

The shipped coefficients were fitted to all runs. Their error on those runs is not an estimate of
their error on new ones; the figures above are the ones to quote. More detail is in
`model/model_card.json`.

---

## Limits

- **One facility, one fluid, one camera setup.** Do not expect the tools to work on other images
  without retraining and new checks.
- **The image scale rests on an assumption.** 0.052155 mm per pixel follows from taking the bright
  band between the walls as the full 5.0 mm channel height. No calibration image was available to
  confirm it. Thicknesses and speeds are proportional to this scale. In frames where the upper wall
  edge is not clear, the upper wall line also comes from the channel height.
- **Thickness is for subcooled inlet only.** The network was not trained or checked on saturated inlet.
- **One person traced all frames** used for training and checking, and part of the frames had also
  been used while the method was developed, so not every score is that of a blind test. The frames
  with single-sided heating were first scored with the columns in which the layer comes near the
  unheated wall left out, and scored again after the thickness was defined in every column.
- **The closeness estimate needs the reference frame of the same run.** It is no better than dividing
  the measured heat flux by a q″<sub>last</sub> predicted from the operating conditions, and for
  saturated inlet it is much worse. Do not use it as a safety margin.
- **The power law describes 31 runs** and has no physical basis beyond them. `correlation.in_range`
  tells whether a point lies in the range of the fit.

---

## Network weights

`model/` holds 13 networks, `vapor_layer_unet_01.pt` to `vapor_layer_unet_13.pt` (49 MB each, 637 MB
together). They were trained in the same way, each with a different run left out, and are stored in
16-bit floating point. In the paper, a frame of a run without a trace is read by the average of the
13: the class probabilities of the networks are averaged before the class of each pixel is taken.

By default only the first file is used, which takes about one thirteenth of the time and gives nearly
the same thickness
(figures below). To read a frame as in the paper, pass the folder:

```python
model = ThicknessModel("model")
```

or `--weights model` on the command line. Any list of files is averaged in the same way. File names
and checksums are in `model/weights_manifest.json`.

The 13 files do not repeat every score in the accuracy table: 13 of the 44 traced frames were read by
further networks, which leave out other runs and are not released.

What the single file changes, checked for this release and not part of the paper:

- On the 15 traced frames of runs that none of the 13 networks was trained on, the median edge error
  is 0.6 to 1.3 px for the single file and 0.6 to 1.35 px for the average, and 13 of the 15 frames
  meet both limits on the edge error (median 2 px, 90th percentile 10 px) with either. The same two
  frames fail with both, each with single-sided heating. Their 90th percentiles are 11.9 and 16.7 px
  with the single file, and 10.1 and 15.7 px with the average. Of the three double-sided frames among
  the 15, all three also stay below 10% joined columns with the average, and two with the single file.
- On 428 frames of 29 runs that none of the 13 networks was trained on, the mean thickness from the
  single file differs from that of the average by a median of 0.015 mm. The difference is below
  0.07 mm in 90% of the readings. The largest is 0.41 mm with double-sided heating and 0.13 mm with
  single-sided heating.
- 16-bit storage changes the edge in 0.1% of the columns, in a few of them by tens of pixels, and the
  mean thickness of a frame by 0.006 mm at most, in 35 frames of five runs.

---

## What is here, and what is not

**Here:** the measurement code (`fbce_flowviz/`), the 13 networks, the fitted coefficients, the model card
(`model/`), a command line (`measure.py`), an example (`examples/`) and tests (`tests/`).

**Not here:** the experimental images, the hand-traced edges, the sensor records, the results of
individual runs and the training code. The FBCE database is experimental data of NASA and the Purdue
University Boiling and Two-Phase Flow Laboratory, published through the facility papers.

---

## Versions

- **1.2.0**: all 13 networks are in `model/` (version 1.1.0 held one). The code and the default, one
  network, are unchanged.
- **1.1.0**: with single-sided heating, the thickness is defined in every illuminated column. Version
  1.0.0 left out the columns in which the layer reaches the unheated wall. The accuracy figures of
  the thickness follow the new definition.
- **1.0.0**: first version.

---

## Citing

If you use these tools, please cite the paper and the FBCE facility paper:

- Manuscript in preparation; this line will be updated.
- I. Mudawar, V.S. Devahdhanush, S.J. Darges, M.M. Hasan, H.K. Nahra, R. Balasubramaniam,
  J.R. Mackey, *Heat transfer and interfacial flow physics of microgravity flow boiling in
  single-side-heated rectangular channel with subcooled inlet conditions - Experiments onboard the
  International Space Station*, Int. J. Heat Mass Transf. 207 (2023) 123998.

Thermophysical properties: E.W. Lemmon, I.H. Bell, M.L. Huber, M.O. McLinden, NIST REFPROP 10.0.

---

## License

MIT, see `LICENSE`. The license covers the code, the trained network and the coefficients in this
repository. It does not cover the experimental data, which is not distributed here.
