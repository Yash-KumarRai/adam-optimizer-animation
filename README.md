# Adam (Adaptive Moment Estimation): step-by-step animation

Interactive demo and animation for the Applied Machine Learning mid-sem assignment
(UPES, CSAI2017P). SGD, momentum, RMSProp and Adam are implemented from scratch in NumPy
and compared on three 2-D loss surfaces (elongated bowl, Rosenbrock valley, Beale function).

## Run
```bash
pip install -r requirements.txt
python animate.py                       # writes output/adam_animation.gif, .mp4 and frame1-4.png
python animate.py --surface "Beale function" --lr 0.2 --noise 0.5
streamlit run app.py                    # interactive: change alpha, beta1, beta2, noise, start point
python make_figures.py                  # regenerates the figures/tables used in the report
```
(`.mp4` output needs `ffmpeg`; use `--no-mp4` to skip it.)

## Files
- `adam_core.py`: optimisers and test surfaces
- `viz.py`: drawing code shared by the animation and the app
- `animate.py`: GIF/MP4 + key-frame screenshots
- `app.py`: Streamlit app
- `make_figures.py`: report figures and tables
