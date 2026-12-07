"""
Explainer video (about 3 min 15) of the project "traffic flows and pollution in Nice".
Midnight-blue background, burnt-in subtitles, no voice-over. English by default; a French
version can be rendered from the same animation.

Render (from this folder, after the analysis scripts):
    manim -r 1920,1080 --fps 30 -o nice_traffic_en scene_nice_traffic.py Video
    VIDEO_LANG=fr manim -r 1920,1080 --fps 30 -o nice_traffic_fr scene_nice_traffic.py Video
then the soundtrack: python music.py <duration> and the ffmpeg merge (see README).
"""
import json
import os
import re
import textwrap

import numpy as np
import pandas as pd
from manim import *

L = os.environ.get("VIDEO_LANG", "en")
C_NIGHT, C_GOLD, C_WHITE = "#0B1A33", "#FFD23F", "#FFFFFF"
C_BLUE, C_ORANGE, C_GREEN, C_PLUM, C_GREY, C_CYAN = "#4FA3E0", "#F0A04B", "#3CC497", "#E0559B", "#A8AEB8", "#5CE1E6"
C_SEA, C_SAND, C_ROAD = "#123E6B", "#C9B37E", "#3A3F4A"
FONT = "DejaVu Sans"
D = "../report/data/"
R = json.load(open("../results.json"))
S, E, SC = R["series"], R["pde_optimisation"], R["scenarios_2030"]

PROF = pd.read_csv(D + "hourly_profile.dat", sep=" ")
LOCK = pd.read_csv(D + "lockdown.dat", sep=" ")
OBS = pd.read_csv(D + "forecast_obs.dat", sep=" ")
FC = pd.read_csv(D + "forecast.dat", sep=" ")
EXPO = pd.read_csv(D + "unit_exposure.dat", sep=" ")
OPT = pd.read_csv(D + "optim_promenade_extended_5_22.dat", sep=" ")
HXMAP = pd.read_csv(D + "map_hx.dat", sep=" ", header=None, names=["h", "x", "c"])
FORCING = pd.read_csv(D + "forcing.dat", sep=" ")


def tr(fr, en):
    return fr if L == "fr" else en


def n(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace(",", "\u202f").replace(".", ",") if L == "fr" else s


def pc(x):
    return f"{n(x)}\u00a0%" if L == "fr" else f"{n(x)}%"


def T_(txt, size=26, color=C_WHITE, **kw):
    return Text(txt, font=FONT, font_size=size, color=color, **kw)


def text_card(lines, size=24, stroke=C_GREY):
    g = VGroup(*[T_(l, size, c) for l, c in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    box = RoundedRectangle(corner_radius=0.12, width=g.width + 0.6, height=g.height + 0.45,
                           fill_color="#000000", fill_opacity=0.4, stroke_color=stroke, stroke_width=1.5)
    return VGroup(box, g)


class Video(Scene):
    # ------------------------------------------------------------ helpers
    def say(self, fr, en, *anims, rt=None, extra=0.0):
        """Subtitle of at most two lines; reading time of about 16 characters per second."""
        txt = tr(fr, en)
        duration = max(3.0, len(txt) / 16) + extra
        if getattr(self, "_sub", None) is not None:
            self.remove(self._sub)
        txt = re.sub(r"(\d) (\d{3})", "\\1\u00a0\\2", txt)
        lines = textwrap.wrap(txt, 70)
        assert len(lines) <= 2, txt
        text = VGroup(*[T_(l, 25) for l in lines]).arrange(DOWN, buff=0.1)
        box = RoundedRectangle(corner_radius=0.12, width=text.width + 0.6, height=text.height + 0.32,
                               fill_color="#000000", fill_opacity=0.62, stroke_width=0)
        self._sub = VGroup(box, text).to_edge(DOWN, buff=0.25)
        self.add(self._sub)
        if anims:
            r = rt or min(duration * 0.7, 3.0)
            self.play(*anims, run_time=r)
            duration -= r
        if duration > 0:
            self.wait(duration)

    def chapter(self, k, fr, en):
        self.clear_scene()
        c = T_(f"{k} · {tr(fr, en)}", 24, C_GOLD).to_corner(UL, buff=0.35)
        anims = [FadeIn(c)]
        if getattr(self, "_chap", None) is not None:
            anims.append(FadeOut(self._chap))
        self.play(*anims, run_time=0.6)
        self._chap = c

    def clear_scene(self):
        keep = {getattr(self, "_chap", None), getattr(self, "_sub", None)}
        objs = [m for m in self.mobjects if m not in keep]
        if objs:
            self.play(*[FadeOut(m) for m in objs], run_time=0.6)

    def construct(self):
        self.camera.background_color = C_NIGHT
        self.intro()
        self.rhythm()
        self.trend()
        self.lockdown()
        self.forecast()
        self.physics()
        self.deliveries()
        self.conclusion()

    # ------------------------------------------------------------ scenery: cross-section of the Promenade
    def scenery(self, y0=-1.2):
        sea = Rectangle(width=5.2, height=0.5, fill_color=C_SEA, fill_opacity=1, stroke_width=0).move_to([-4.5, y0 - 0.25, 0])
        waves = VGroup(*[FunctionGraph(lambda x, k=k: y0 - 0.12 + 0.04 * np.sin(6 * x + k), x_range=[-7.1, -1.9],
                                        color="#2C6FA8", stroke_width=2) for k in range(2)])
        beach = Rectangle(width=0.3, height=0.5, fill_color=C_SAND, fill_opacity=1, stroke_width=0).move_to([-1.75, y0 - 0.25, 0])
        road = Rectangle(width=0.9, height=0.5, fill_color=C_ROAD, fill_opacity=1, stroke_width=0).move_to([-1.15, y0 - 0.25, 0])
        ground = Rectangle(width=6.5, height=0.5, fill_color="#26324A", fill_opacity=1, stroke_width=0).move_to([2.55, y0 - 0.25, 0])
        rng = np.random.default_rng(3)
        blocks = VGroup()
        for k in range(11):
            h = rng.uniform(0.7, 1.7)
            b = Rectangle(width=0.42, height=h, fill_color="#33415C", fill_opacity=1, stroke_color="#4A5A7A", stroke_width=1)
            b.move_to([-0.2 + 0.55 * k, y0 + h / 2, 0])
            windows = VGroup(*[Square(0.07, fill_color=C_GOLD, fill_opacity=0.7 if rng.random() < 0.5 else 0.1, stroke_width=0)
                           .move_to(b.get_bottom() + UP * (0.25 + 0.25 * j) + RIGHT * dx)
                           for j in range(int(h / 0.25) - 1) for dx in (-0.09, 0.09)])
            blocks.add(VGroup(b, windows))
        return VGroup(sea, waves, beach, road, ground, blocks)

    # ------------------------------------------------------------ 0. introduction
    def intro(self):
        title = T_(tr("Respirer sur la Promenade", "Breathing on the Promenade"), 54).shift(UP * 1.6)
        subtitle = T_(tr("Flux de transport, livraisons et pollution de l'air à Nice",
                     "Traffic, deliveries and air pollution in Nice"), 26, C_GREY).next_to(title, DOWN, 0.35)
        scn = self.scenery()
        cars = VGroup(*[RoundedRectangle(corner_radius=0.03, width=0.16, height=0.08, fill_color=c, fill_opacity=1,
                                             stroke_width=0).move_to([-1.15 + dx, -1.33, 0])
                            for dx, c in ((-0.3, "#FF6B6B"), (0.05, C_BLUE), (0.3, C_GOLD))])
        self.play(Write(title), FadeIn(subtitle), run_time=2)
        self.play(FadeIn(scn), FadeIn(cars), run_time=1.5)
        self.say("Nice vit sur une bande étroite, entre la mer et les collines.",
                 "Nice lives on a narrow strip between the sea and the hills.")
        self.say("Habitants, touristes et camionnettes de livraison empruntent les mêmes axes.",
                 "Residents, tourists and delivery vans all share the same roads.",
                 cars.animate.shift(RIGHT * 0.25), rt=2)
        gas = VGroup(*[Circle(radius=0.05 + 0.03 * k, color=C_GREY, fill_opacity=0.25, stroke_width=0)
                       .move_to([-1.15 + 0.15 * np.cos(k), -0.9 + 0.18 * k, 0]) for k in range(6)])
        no2 = T_("NO₂", 34, C_ORANGE).move_to([-1.0, 0.7, 0])
        self.say("Les moteurs rejettent du dioxyde d'azote, le NO₂, un gaz qui irrite les poumons.",
                 "Engines release nitrogen dioxide, NO₂, a gas that irritates the lungs.",
                 FadeIn(gas, lag_ratio=0.2), Write(no2))
        q = T_(tr("Comment organiser les flux pour moins polluer ?",
                  "How can traffic be organised to pollute less?"), 32, C_GOLD).shift(UP * 2.9)
        self.play(FadeOut(title), FadeOut(subtitle), run_time=0.5)
        self.say("La question : comment organiser les transports et les livraisons pour moins polluer ?",
                 "The question: how should transport and deliveries be organised to pollute less?",
                 FadeIn(q))
        self.say("Pour y répondre, on part de mesures réelles de l'air, heure par heure, depuis 2019.",
                 "To answer it, we start from real hourly air measurements going back to 2019.")

    # ------------------------------------------------------------ 1. the rhythm of a day
    def rhythm(self):
        self.chapter(1, "Le rythme de la ville", "The city's rhythm")
        ax = Axes(x_range=[0, 24, 4], y_range=[0, 42, 10], x_length=9.5, y_length=4.4,
                  axis_config={"color": C_GREY, "include_numbers": False}, tips=False).shift(UP * 0.4)
        xl = VGroup(*[T_(f"{h} h" if L == "fr" else f"{h}:00", 18, C_GREY).next_to(ax.c2p(h, 0), DOWN, 0.12) for h in range(0, 25, 4)])
        yl = VGroup(*[T_(str(v), 18, C_GREY).next_to(ax.c2p(0, v), LEFT, 0.12) for v in (10, 20, 30, 40)])
        unit = T_("µg/m³", 18, C_GREY).next_to(ax.c2p(0, 42), UP, 0.1)
        h = PROF.h.values

        def curve(col, c, w=5):
            return ax.plot_line_graph(h, PROF[col].values, line_color=c, stroke_width=w, add_vertex_dots=False)
        week, sun = curve("week", C_ORANGE), curve("sun", C_CYAN)
        lab_s = T_(tr("jours de semaine", "weekdays"), 20, C_ORANGE).next_to(ax.c2p(19, PROF["week"].max()), UP, 0.1)
        lab_d = T_(tr("dimanche", "Sunday"), 20, C_CYAN).next_to(ax.c2p(13, PROF["sun"][13]), DOWN, 0.15)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(unit), run_time=1)
        self.say("À la station de la Promenade des Anglais, le NO₂ suit l'agenda de la ville.",
                 "At the Promenade des Anglais station, NO₂ follows the city's daily schedule.",
                 Create(week), FadeIn(lab_s), rt=2.5)
        self.say("Presque rien à 5 h du matin, puis la pointe du matin, et un pic vers 19 h.",
                 "Almost nothing at 5 a.m., then the morning rush, and a peak around 7 p.m.")
        self.say(f"Le dimanche, avec moins de voitures, la courbe s'abaisse d'environ un quart.",
                 f"On Sundays, with fewer cars, the curve drops by about a quarter.",
                 Create(sun), FadeIn(lab_d), rt=2.5)
        self.say("Le trafic laisse donc une signature très nette dans l'air.",
                 "So traffic leaves a very clear fingerprint in the air.")

    # ------------------------------------------------------------ 2. the trend since 2019
    def trend(self):
        self.chapter(2, "Moins de pollution, plus de trafic", "Less pollution, more traffic")
        obs = S["forecast"]["observed_annual"]
        years = [str(a) for a in range(2019, 2027)]
        ax = Axes(x_range=[2018.4, 2026.6, 1], y_range=[0, 40, 10], x_length=9, y_length=4.2,
                  axis_config={"color": C_GREY}, tips=False).shift(UP * 0.5 + LEFT * 0.3)
        bar_group = VGroup()
        for a in years:
            v = obs[a]
            b = Rectangle(width=0.62, height=ax.c2p(0, v)[1] - ax.c2p(0, 0)[1], fill_color=C_ORANGE, fill_opacity=0.85,
                          stroke_width=0)
            b.move_to(ax.c2p(int(a), v / 2))
            bar_group.add(VGroup(b, T_(n(v, 1), 18).next_to(b, UP, 0.08), T_(a, 17, C_GREY).next_to(ax.c2p(int(a), 0), DOWN, 0.12)))
        self.play(Create(ax.x_axis), run_time=0.5)
        self.say("Bonne nouvelle : le NO₂ moyen de la Promenade a été divisé par deux depuis 2019.",
                 "Good news: average NO₂ on the Promenade has halved since 2019.",
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bar_group], lag_ratio=0.2), rt=3)
        traffic = VGroup(T_(tr("Trafic sur l'A8 à Nice", "Traffic on the A8 at Nice"), 22, C_CYAN),
                        T_(tr(f"{n(SC['flows']['tmja_2024']['190'])} véhicules par jour, en hausse",
                              f"{n(SC['flows']['tmja_2024']['190'])} vehicles a day, and rising"), 22, C_CYAN))
        traffic.arrange(DOWN, aligned_edge=LEFT, buff=0.1).to_corner(UR, buff=0.6).shift(DOWN * 0.5)
        self.say("Pourtant, il n'y a pas moins de voitures : le trafic de l'autoroute continue d'augmenter.",
                 "Yet there are no fewer cars: motorway traffic keeps growing.",
                 FadeIn(traffic, shift=LEFT))
        self.say("La baisse vient des moteurs : chaque véhicule pollue environ 11 % de moins chaque année.",
                 "The drop comes from engines: each vehicle pollutes about 11% less every year.")
        self.say("Une fois corrigée de la météo, la tendance est nette : moins 10 % par an.",
                 "Once the weather is taken out, the trend is clear: down 10% a year.")

    # ------------------------------------------------------------ 3. the lockdown
    def lockdown(self):
        self.chapter(3, "2020 : l'expérience naturelle", "2020: a natural experiment")
        c = LOCK.dropna(subset=["no2_P"])
        ax = Axes(x_range=[-30, 210, 30], y_range=[0, 80, 20], x_length=10, y_length=4.2,
                  axis_config={"color": C_GREY}, tips=False).shift(UP * 0.5)
        month = VGroup(*[T_(m_, 17, C_GREY).next_to(ax.c2p(j, 0), DOWN, 0.12)
                        for j, m_ in zip([0, 31, 60, 91, 121, 152, 182],
                                         tr("janv févr mars avr mai juin juil", "Jan Feb Mar Apr May Jun Jul").split())])
        zone = Rectangle(width=ax.c2p(130, 0)[0] - ax.c2p(76, 0)[0], height=4.2, fill_color=C_GREY, fill_opacity=0.15,
                         stroke_width=0).move_to([(ax.c2p(76, 0)[0] + ax.c2p(130, 0)[0]) / 2, ax.c2p(0, 40)[1], 0])
        zl = T_(tr("confinement", "lockdown"), 20, C_GREY).next_to(zone, UP, 0.05)
        r19 = LOCK.dropna(subset=["no2_P_2019"])
        l19 = ax.plot_line_graph(r19.day.values, r19.no2_P_2019.values, line_color=C_GREY, stroke_width=3, add_vertex_dots=False)
        l20 = ax.plot_line_graph(c.day.values, c.no2_P.values, line_color=C_ORANGE, stroke_width=5, add_vertex_dots=False)
        o3 = LOCK.dropna(subset=["o3_A"])
        lo3 = ax.plot_line_graph(o3.day.values, o3.o3_A.values, line_color=C_GREEN, stroke_width=3, add_vertex_dots=False)
        leg = VGroup(VGroup(Line(ORIGIN, RIGHT * 0.4, color=C_ORANGE, stroke_width=5), T_(tr("NO₂ 2020", "NO₂ 2020"), 18)).arrange(RIGHT, buff=0.1),
                     VGroup(Line(ORIGIN, RIGHT * 0.4, color=C_GREY), T_(tr("NO₂ 2019, même période", "NO₂ 2019, same period"), 18)).arrange(RIGHT, buff=0.1),
                     VGroup(Line(ORIGIN, RIGHT * 0.4, color=C_GREEN), T_(tr("ozone 2020", "ozone 2020"), 18)).arrange(RIGHT, buff=0.1))
        leg.arrange(DOWN, aligned_edge=LEFT, buff=0.08).to_corner(UR, buff=0.5).shift(DOWN * 0.4)
        yl = VGroup(*[T_(str(v), 17, C_GREY).next_to(ax.c2p(-30, v), LEFT, 0.1) for v in (20, 40, 60, 80)],
                    T_("µg/m³", 17, C_GREY).next_to(ax.c2p(-30, 80), UP, 0.15))
        self.play(Create(ax), FadeIn(month), FadeIn(yl), run_time=1)
        self.say("Au printemps 2020, le confinement vide les rues du jour au lendemain.",
                 "In spring 2020, lockdown emptied the streets overnight.",
                 FadeIn(zone), FadeIn(zl), Create(l19), rt=2)
        self.say("C'est une expérience grandeur nature : le trafic s'arrête, la mer et le soleil restent.",
                 "It is a real-life experiment: traffic stops, while the sea and the sun stay the same.",
                 Create(l20), FadeIn(leg[:2]), rt=3)
        big_number = T_(f"−{pc(-100 * S['lockdown']['no2_P']['effect'])}", 56, C_ORANGE)
        big_number = VGroup(BackgroundRectangle(big_number, color=C_NIGHT, fill_opacity=0.85, buff=0.12), big_number).move_to(ax.c2p(103, 64))
        self.say("À météo égale, le NO₂ plonge de 57 %. Le trafic en explique donc au moins 57 %.",
                 "With the weather held equal, NO₂ falls by 57%. So traffic causes at least 57% of it.",
                 FadeIn(big_number, scale=1.4))
        self.say("Autre leçon : les particules fines ne baissent pas, et l'ozone monte même un peu.",
                 "Another lesson: fine particles do not fall, and ozone even rises a little.",
                 FadeOut(big_number), Create(lo3), FadeIn(leg[2]), rt=2)

    # ------------------------------------------------------------ 4. forecast
    def forecast(self):
        self.chapter(4, "Et en 2030 ?", "What about 2030?")
        ax = Axes(x_range=[2019, 2031, 1], y_range=[0, 50, 10], x_length=10.5, y_length=4.2,
                  axis_config={"color": C_GREY}, tips=False).shift(UP * 0.5)
        years = VGroup(*[T_(str(a), 16, C_GREY).next_to(ax.c2p(a, 0), DOWN, 0.12) for a in range(2019, 2031, 2)])
        o = OBS.dropna()
        lo = ax.plot_line_graph(o.month.values, o.obs.values, line_color=C_ORANGE, stroke_width=3, add_vertex_dots=False)
        pts_h = [ax.c2p(x, y) for x, y in zip(FC.month, FC.high)]
        pts_b = [ax.c2p(x, y) for x, y in zip(FC.month[::-1], FC.low[::-1])]
        fan = Polygon(*pts_h, *pts_b, fill_color=C_BLUE, fill_opacity=0.3, stroke_width=0)
        lp = ax.plot_line_graph(FC.month.values, FC["mean"].values, line_color=C_BLUE, stroke_width=4, add_vertex_dots=False)
        eu = DashedLine(ax.c2p(2019, 20), ax.c2p(2031, 20), color=C_PLUM)
        who = DashedLine(ax.c2p(2019, 10), ax.c2p(2031, 10), color=C_GREEN)
        l_eu = T_(tr("limite européenne 2030", "EU limit from 2030"), 18, C_PLUM).next_to(ax.c2p(2019.2, 20), UP, 0.05, aligned_edge=LEFT)
        l_who = T_(tr("repère de l'OMS", "WHO guideline"), 18, C_GREEN).next_to(ax.c2p(2019.2, 10), DOWN, 0.05, aligned_edge=LEFT)
        yl = VGroup(*[T_(str(v), 17, C_GREY).next_to(ax.c2p(2019, v), LEFT, 0.1) for v in (10, 20, 30, 40, 50)],
                    T_("µg/m³", 17, C_GREY).next_to(ax.c2p(2019, 50), UP, 0.15))
        self.play(Create(ax), FadeIn(years), FadeIn(yl), Create(lo), run_time=2)
        self.say("Un modèle de séries temporelles apprend la tendance et les saisons de ces mesures.",
                 "A time-series model learns the trend and the seasons in these measurements.")
        self.say("Testé sur 2025 et 2026, il se trompe en moyenne d'à peine 1 µg/m³ par mois.",
                 "Tested on 2025 and 2026, it is off by barely 1 µg/m³ per month on average.")
        a30 = SC["trend_no2"]
        val = T_(f"2030 : {n(a30, 1)} µg/m³" if L == "fr" else f"2030: {n(a30, 1)} µg/m³", 30, C_BLUE).move_to(ax.c2p(2028.3, 32))
        self.say("Prolongé, il prévoit environ 12 µg/m³ en 2030, avec une marge d'incertitude.",
                 "Extended forward, it forecasts about 12 µg/m³ in 2030, with a margin of uncertainty.",
                 FadeIn(fan), Create(lp), FadeIn(val), rt=3)
        self.say("C'est sous la future limite européenne, mais encore au-dessus du repère de l'OMS.",
                 "That is below the future EU limit, but still above the WHO guideline.",
                 Create(eu), Create(who), FadeIn(l_eu), FadeIn(l_who), rt=2)
        self.say("Le progrès des moteurs ne suffira pas : il faut aussi organiser les flux.",
                 "Cleaner engines will not be enough: traffic itself has to be organised.")

    # ------------------------------------------------------------ 5. the physics: breeze and air layer
    def physics(self):
        self.chapter(5, "Le même gramme ne pèse pas pareil", "Not every gram counts the same")
        y0 = -1.2
        scn = self.scenery(y0)
        self.play(FadeIn(scn), run_time=1)
        xs = np.sort(HXMAP.x.unique())
        SX = 0.0045  # scale: 1 m = 0.0045 screen units; the road starts at x = -1.6

        def x_screen(x):
            return -1.6 + x * SX

        t = ValueTracker(6.0)

        def plume():
            h = t.get_value() % 24
            h0, h1 = int(h), (int(h) + 1) % 24
            w = h - int(h)
            c0 = HXMAP[HXMAP.h == h0].set_index("x").c.reindex(xs).values
            c1 = HXMAP[HXMAP.h == h1].set_index("x").c.reindex(xs).values
            c = (1 - w) * c0 + w * c1 - 13.6
            high = np.clip(c, 0, None) * 0.07
            pts = [[x_screen(x), y0 + hh, 0] for x, hh in zip(xs, high)]
            poly = Polygon([x_screen(xs[0]), y0, 0], *pts, [x_screen(xs[-1]), y0, 0], stroke_width=0,
                           fill_color=C_PLUM, fill_opacity=0.55)
            return poly

        def wind():
            h = t.get_value() % 24
            u = float(np.interp(h, FORCING.h, FORCING.u, period=24))
            a = Arrow([-4.2 - 0.6 * u, 2.0, 0], [-4.2 + 0.6 * u, 2.0, 0], color=C_CYAN, buff=0, stroke_width=6,
                      max_tip_length_to_length_ratio=0.35) if abs(u) > 0.15 else Dot([-4.2, 2.0, 0], color=C_CYAN)
            lab = T_(tr("brise de mer" if u > 0.15 else ("brise de terre" if u < -0.15 else "air calme"),
                        "sea breeze" if u > 0.15 else ("land breeze" if u < -0.15 else "calm air")), 20, C_CYAN)
            return VGroup(a, lab.next_to([-4.2, 2.0, 0], UP, 0.25))

        def layer():
            h = t.get_value() % 24
            hc = float(np.interp(h, FORCING.h, FORCING.hcl, period=24))
            yy = y0 + 0.4 + hc / 750 * 3.2
            line = DashedLine([-7, yy, 0], [7, yy, 0], color=C_GOLD, stroke_width=2)
            return VGroup(line, T_(tr("plafond de mélange", "mixing ceiling"), 18, C_GOLD).next_to([5.6, yy, 0], UP, 0.05))

        def clock():
            h = t.get_value() % 24
            hh, mm = int(h), int((h % 1) * 60)
            return T_(f"{hh:02d} h {mm:02d}" if L == "fr" else f"{hh:02d}:{mm:02d}", 34, C_WHITE).to_corner(UR, buff=0.5).shift(DOWN * 0.4)

        pan, wnd, co, ho = (always_redraw(plume), always_redraw(wind), always_redraw(layer), always_redraw(clock))
        self.add(pan, wnd, co, ho)
        self.say("Où va le gaz une fois sorti du pot d'échappement ? Tout dépend de l'heure.",
                 "Where does the gas go once it leaves the exhaust? It all depends on the time of day.")
        self.say("L'après-midi, la brise de mer pousse la pollution vers la ville et l'air se mélange haut.",
                 "In the afternoon, the sea breeze pushes pollution inland and the air mixes high up.",
                 t.animate.set_value(14.0), rt=5)
        self.say("Le soir, le vent tombe et le plafond d'air s'abaisse : la pollution stagne près des gens.",
                 "In the evening, the wind drops and the air ceiling sinks: pollution lingers near people.",
                 t.animate.set_value(19.5), rt=5)
        self.say("La nuit, la brise de terre emporte ce qui reste vers la mer, où personne ne vit.",
                 "At night, the land breeze carries what is left out to sea, where nobody lives.",
                 t.animate.set_value(26.5), rt=5)
        self.say("Une équation de transport, calée sur les mesures, chiffre ce phénomène heure par heure.",
                 "A transport equation, fitted to the measurements, puts numbers on this hour by hour.")
        for m in (pan, wnd, co, ho):
            m.clear_updaters()

    # ------------------------------------------------------------ 6. deliveries
    def deliveries(self):
        self.chapter(6, "Livrer au bon moment", "Delivering at the right time")
        ax = Axes(x_range=[-0.5, 23.5, 2], y_range=[0, 8, 2], x_length=10.5, y_length=3.0,
                  axis_config={"color": C_GREY}, tips=False).shift(UP * 1.2)
        xl = VGroup(*[T_(f"{h} h" if L == "fr" else f"{h}:00", 16, C_GREY).next_to(ax.c2p(h, 0), DOWN, 0.1) for h in range(0, 24, 3)])
        ttl = T_(tr("Pollution respirée par les riverains pour 1 gramme émis à chaque heure",
                    "Pollution breathed by residents for each gram emitted at each hour"), 20, C_GREY).next_to(ax, UP, 0.15)
        bars = VGroup()
        for h, v in zip(EXPO.h, EXPO.promenade):
            hgt = max(ax.c2p(0, v)[1] - ax.c2p(0, 0)[1], 0.01)
            bars.add(Rectangle(width=0.32, height=hgt, fill_color=C_BLUE, fill_opacity=0.85, stroke_width=0)
                     .move_to(ax.c2p(h, 0) + UP * hgt / 2))
        self.play(Create(ax.x_axis), FadeIn(xl), FadeIn(ttl), run_time=1)
        self.say("On peut alors calculer ce que coûte, pour les riverains, un gramme émis à chaque heure.",
                 "We can then work out what one gram emitted at each hour costs the people living nearby.",
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.05), rt=3)
        self.say("Sur la Promenade, l'écart va de presque rien la nuit à beaucoup au moment des bascules de brise.",
                 "On the Promenade, it ranges from almost nothing at night to a lot when the breeze turns.")
        # vans: before / after
        y_l = -1.15
        base = T_(tr("livraisons aujourd'hui", "deliveries today"), 20, C_ORANGE).move_to([0, y_l - 1.0, 0]).to_edge(LEFT, buff=0.4)

        def vans(series, colour):
            g = VGroup()
            for h, p in zip(series.index, series.values):
                k = int(round(p * 20))
                for j in range(k):
                    g.add(RoundedRectangle(corner_radius=0.03, width=0.28, height=0.12, fill_color=colour, fill_opacity=1,
                                           stroke_width=0).move_to([ax.c2p(h, 0)[0], y_l - 0.16 * j, 0]))
            return g
        av = vans(OPT.set_index("h").before, C_ORANGE)
        ap = vans(OPT.set_index("h").after, C_GREEN)
        self.say("Aujourd'hui, les livraisons se font en journée, quand les magasins sont ouverts.",
                 "Today, deliveries happen during the day, while shops are open.",
                 FadeIn(av, lag_ratio=0.02), FadeIn(base), rt=2)
        new = T_(tr("livraisons optimisées", "optimised deliveries"), 20, C_GREEN).move_to(base)
        self.say("Un programme d'optimisation les déplace vers les heures où elles pèsent le moins.",
                 "An optimisation program moves them to the hours when they do the least harm.",
                 ReplacementTransform(av, ap), ReplacementTransform(base, new), rt=3)
        g = E["optimisation"]["promenade"]["extended_5_22"]["exposure_gain"] * 100
        r = E["optimisation"]["street"]["extended_5_22"]["exposure_gain"] * 100
        res = text_card([(tr(f"Riverains de la Promenade : −{pc(g)}", f"Promenade residents: −{pc(g)}"), C_GREEN),
                           (tr(f"Rue intérieure : −{pc(r)}", f"Inner-city street: −{pc(r)}"), C_GREEN),
                           (tr("Même nombre de livraisons, même nombre de véhicules",
                               "Same deliveries, same number of vehicles"), C_WHITE)], 24, C_GREEN)
        res.move_to(UP * 1.4)
        self.play(FadeOut(VGroup(ax, xl, ttl, bars)), run_time=0.6)
        self.say("Résultat : 37 % de pollution respirée en moins sur la Promenade, sans retirer un véhicule.",
                 "Result: 37% less pollution breathed along the Promenade, without removing a single vehicle.",
                 FadeIn(res, shift=UP), rt=2)
        self.say("Dans une rue de l'intérieur, la bonne heure est plutôt le milieu de journée : 12 % de gain.",
                 "In an inner-city street, the best time is rather midday: a 12% gain.")

    # ------------------------------------------------------------ 7. conclusion
    def conclusion(self):
        self.chapter(7, "À retenir", "Key takeaways")
        pts = text_card([
            (tr("1. Le trafic fait au moins 57 % du NO₂ au bord de la Promenade.",
                "1. Traffic causes at least 57% of NO₂ along the Promenade."), C_WHITE),
            (tr("2. Le NO₂ baisse de 10 % par an grâce aux moteurs plus propres.",
                "2. NO₂ falls 10% a year thanks to cleaner engines."), C_WHITE),
            (tr("3. Prévision 2030 : environ 12 µg/m³, au-dessus du repère de l'OMS.",
                "3. 2030 forecast: about 12 µg/m³, above the WHO guideline."), C_WHITE),
            (tr("4. Livrer aux bonnes heures : jusqu'à −37 % d'exposition.",
                "4. Delivering at the right hours: up to −37% exposure."), C_GREEN)], 26, C_GOLD).shift(UP * 0.6)
        self.play(FadeIn(pts, shift=UP), run_time=1.5)
        self.say("En résumé : l'heure à laquelle on roule compte presque autant que le nombre de véhicules.",
                 "In short: when vehicles drive matters almost as much as how many there are.")
        self.say("Limites : le trafic est déduit du NO₂, et la part des livraisons est une hypothèse.",
                 "Caveats: traffic is inferred from NO₂, and the share of deliveries is an assumption.")
        self.say("Données ouvertes : AtmoSud via OpenAQ, NOAA, Overture Maps et ministère des Transports.",
                 "Open data: AtmoSud via OpenAQ, NOAA, Overture Maps and the French Transport Ministry.")
        self.clear_scene()
        end = T_(tr("Respirer sur la Promenade", "Breathing on the Promenade"), 44, C_GOLD)
        self.play(FadeIn(end), run_time=1.2)
        self.wait(2.5)
        self.play(FadeOut(end), FadeOut(self._chap), FadeOut(self._sub), run_time=1.5)
