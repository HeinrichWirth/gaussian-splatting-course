"""Numerical and publishing checks. Run: python -m unittest discover -s tests -v"""

import contextlib
import io
import math
from pathlib import Path
import re
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np

import course_demos as demos
from scripts.build_lessons import CHAPTERS, PUBLISHED_LESSONS, github_markdown, markdown_target, rewrite_links

ROOT = Path(__file__).resolve().parents[1]


class GaussianTests(unittest.TestCase):
    def test_reference_values_and_symmetry(self):
        for x, expected in [(2, 1), (4, 0.6065306597126334),
                            (6, 0.1353352832366127), (8, 0.011108996538242306)]:
            self.assertAlmostEqual(demos.gaussian_steps(x, 2, 2)["weight"], expected, places=14)
            self.assertAlmostEqual(demos.gaussian_steps(4-x, 2, 2)["weight"], expected, places=14)
        steps = demos.gaussian_steps(0, 2, 2)
        self.assertEqual([steps[k] for k in ("offset", "standardized", "squared", "exponent")], [-2, -1, 1, -0.5])

    def test_scale_and_translation(self):
        self.assertAlmostEqual(demos.gaussian_steps(4, 2, 2)["weight"], demos.gaussian_steps(7, 3, 4)["weight"])
        self.assertLess(demos.gaussian_steps(4, 2, 1)["weight"], demos.gaussian_steps(4, 2, 2)["weight"])
        for sigma in (0.25, 1, 3):
            self.assertEqual(demos.gaussian_steps(2, 2, sigma)["weight"], 1)
        np.testing.assert_allclose(demos.gaussian_values([2, 4, 6, 8], 2, 2), [1, .6065306597126334, .1353352832366127, .011108996538242306])

    def test_invalid_inputs(self):
        for sigma in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                demos.gaussian_steps(4, 2, sigma)
        with self.assertRaises(ValueError):
            demos.gaussian_values([1, math.nan], 2, 1)

    def test_fixed_viewport_and_sample_independence(self):
        figures = [demos.gaussian_figure(mu=2, sigma=2, x=x, language="en") for x in (0, 4)]
        np.testing.assert_array_equal(figures[0].axes[0].lines[0].get_ydata(), figures[1].axes[0].lines[0].get_ydata())
        for fig in figures + [demos.gaussian_figure(mu=-3, sigma=.25, x=12)]:
            self.assertEqual(fig.axes[0].get_xlim(), (-12, 12))
            self.assertEqual(fig.axes[0].get_ylim(), (0, 1.05))


class SceneTests(unittest.TestCase):
    def test_scene_determinism_and_projection(self):
        one, two = demos.scene_data(), demos.scene_data()
        self.assertEqual(one["means"].shape, (192, 3))
        for key in one:
            np.testing.assert_array_equal(one[key], two[key])
        one["means"][0, 0] = 999
        self.assertNotEqual(demos.scene_data()["means"][0, 0], 999)
        for azimuth, elevation in [(0, 0), (-55, 24), (180, 80), (90, -10)]:
            means, covs, depth = demos.project_scene(two, azimuth, elevation)
            self.assertEqual(means.shape, (192, 2))
            self.assertTrue(np.all(np.linalg.eigvalsh(covs) > 0))
            self.assertTrue(np.all(np.isfinite(depth)))
        data = dict(means=np.array([[0., 0., .75]]), covariances=np.array([np.eye(3)*.25]),
                    colors=np.array([[1., 0., 0.]]), opacities=np.array([.5]))
        _, covs, _ = demos.project_scene(data, 43, 31)
        np.testing.assert_allclose(covs[0], np.eye(2)*.25, atol=1e-14)

    def test_alpha_compositing_at_pixel_center(self):
        background = np.array([244, 247, 251])/255
        data = dict(means=np.array([[-1., 0., .75], [1., 0., .75]]),
                    covariances=np.repeat((np.eye(3)*.04)[None], 2, axis=0),
                    colors=np.array([[1., 0., 0.], [0., 0., 1.]]), opacities=np.array([.5, .5]))
        image = demos.render_scene(data, azimuth=0, elevation=0, size=33)
        np.testing.assert_allclose(image[16,16], .5*data["colors"][1]+.25*data["colors"][0]+.25*background)
        reversed_data = {key: value[::-1].copy() for key, value in data.items()}
        np.testing.assert_allclose(image, demos.render_scene(reversed_data, azimuth=0, elevation=0, size=33))
        absent = demos.render_scene(data, azimuth=0, elevation=0, selected=0, opacity=0, isolate=True, size=33)
        np.testing.assert_allclose(absent, np.broadcast_to(background, absent.shape))
        opaque = demos.render_scene(data, azimuth=0, elevation=0, selected=1, opacity=1, isolate=True, size=33)
        np.testing.assert_allclose(opaque[16,16], data["colors"][1])
        self.assertTrue(np.any(opaque[0,0] != data["colors"][1]))


class WidgetTests(unittest.TestCase):
    def test_bilingual_controls_and_reset(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for language in ("ru", "en"):
                lab = demos.gaussian_lab(language)
                controls = lab.course_controls
                controls["preset"].value = "narrow"
                self.assertEqual(controls["sigma"].value, 1)
                controls["mu"].value = -3
                controls["x"].value = 12
                controls["reset"].click()
                self.assertEqual([controls[n].value for n in ("mu", "sigma", "x")], [2, 2, 4])
                lab.close()
                scene = demos.scene_lab(language)
                controls = scene.course_controls
                controls["azimuth"].value = 45
                controls["selected"].value = 128
                self.assertAlmostEqual(controls["opacity"].value, .88)
                controls["isolate"].value = True
                controls["opacity"].value = 0
                controls["mode"].value = "centers"
                self.assertEqual(controls["azimuth"].value, 45)
                controls["mode"].value = "contours"
                controls["mode"].value = "composite"
                controls["reset"].click()
                self.assertEqual(controls["azimuth"].value, -55)
                self.assertFalse(controls["isolate"].value)
                self.assertEqual(controls["selected"].value, 0)
                scene.close()
        self.assertEqual(plt.get_fignums(), [])


class MaterialTests(unittest.TestCase):
    def test_notebook_links_preserve_labels_anchors_and_language(self):
        for language in ("ru", "en"):
            other = "en" if language == "ru" else "ru"
            source = ROOT / "notebooks" / language / "camera-03.ipynb"
            target = markdown_target(language, 3, "camera")
            suffix = "-en" if language == "en" else ""
            other_suffix = "-en" if other == "en" else ""
            for chapter in CHAPTERS:
                with self.subTest(language=language, chapter=chapter):
                    text = (f"[Next topic]({chapter}-01.ipynb#example) "
                            f"[Translation](../{other}/{chapter}-01.ipynb#example)")
                    expected = (f"[Next topic]({chapter}-01{suffix}.md#example) "
                                f"[Translation](../{other}/{chapter}-01{other_suffix}.md#example)")
                    self.assertEqual(rewrite_links(text, source, target), expected)

    def test_unrecognized_notebook_name_remains_a_valid_local_link(self):
        source = ROOT / "notebooks" / "ru" / "camera-03.ipynb"
        target = markdown_target("ru", 3, "camera")
        self.assertEqual(rewrite_links("[Appendix](appendix.ipynb#notes)", source, target),
                         "[Appendix](../../notebooks/ru/appendix.ipynb#notes)")

    def test_github_math_cannot_become_markdown_headings(self):
        # This exact layout broke on GitHub: bare equals signs became headings.
        source = "Before $x=1$.\n\n$$\nx^2\n=\nx\\cdot x\n$$\n\nAfter."
        expected = "Before $x=1$.\n\n```math\nx^2\n=\nx\\cdot x\n```\n\nAfter."
        self.assertEqual(github_markdown(source), expected)
        self.assertEqual(github_markdown("$$x^2=4$$"), "```math\nx^2=4\n```")

    def test_github_math_keeps_examples_and_details_intact(self):
        example = '```python\ntext = "$$"\n```\n\n'
        details = "<details>\n<summary>Answer</summary>\n\n$$\nx=1\n$$\n\n</details>"
        expected = example + details.replace("$$\nx=1\n$$", '<div align="center">\n\n$`\\displaystyle x=1`$\n\n</div>')
        self.assertEqual(github_markdown(example + details), expected)
        for source in ("$$\nx=1", "$$\n$$"):
            with self.assertRaises(ValueError):
                github_markdown(source)

    def test_github_mixed_math_in_details_isolates_display_formula(self):
        # GitHub rendered this lesson-4 answer's display formula as literal
        # code while its ordinary inline determinant still rendered as math.
        matrix = r"\frac14\begin{bmatrix}1&0\\0&4\end{bmatrix}=\begin{bmatrix}0.25&0\\0&1\end{bmatrix}."
        source = ("Outside $x=1$.\n\n<details>\n<summary>Answer</summary>\n\n"
                  "The determinant is $4\\cdot1-0\\cdot0=4$.\n\n"
                  f"$$\n{matrix}\n$$\n\nThen $A>0$.\n\n</details>\n")
        expected = ("Outside $x=1$.\n\n<details>\n<summary>Answer</summary>\n\n"
                    "The determinant is $4\\cdot1-0\\cdot0=4$.\n\n"
                    f'<div align="center">\n\n$`\\displaystyle {matrix}`$\n\n</div>\n\nThen $A>0$.\n\n</details>\n')
        self.assertEqual(github_markdown(source), expected)
        self.assertEqual(github_markdown(expected), expected)

    def test_github_details_protection_preserves_code_escapes_and_attributes(self):
        preserved = (r"Literal \$5; `price = '$x$'`; ``$n$ and `nested` code``; "
                     "$`q`$; <span title='$attribute$'>text</span>.\n"
                     "````markdown\n<details>\n```math\nx=$fake$\n```\n</details>\n````\n")
        prose = r"$x<y$ and $y>0$; $\text{\$}n$; \\$z$."
        source = "<details>\n<summary>Answer</summary>\n\n" + preserved + prose + "\n\n$$\nx=1\n$$\n\n</details>"
        expected = "<details>\n<summary>Answer</summary>\n\n" + preserved + prose + '\n\n<div align="center">\n\n$`\\displaystyle x=1`$\n\n</div>\n\n</details>'
        self.assertEqual(github_markdown(source), expected)

    def test_github_details_protection_handles_nested_scopes(self):
        source = ("<details open>\n<summary>Outer $a$</summary>\n\n$b$.\n\n"
                  "<details>\n<summary>Inner</summary>\n\n$c$.\n\n$$\nc=3\n$$\n\n</details>\n\n$d$.\n\n</details>\n\n"
                  "<details>\n<summary>Unrelated</summary>\n\n$e$.\n\n</details>")
        expected = source.replace("$$\nc=3\n$$", '<div align="center">\n\n$`\\displaystyle c=3`$\n\n</div>')
        self.assertEqual(github_markdown(source), expected)

    def test_github_details_display_handles_equals_lines_and_rejects_comments(self):
        wrap = lambda tex: "<details>\n<summary>Answer</summary>\n\n$$\n" + tex + "\n$$\n\n</details>"
        tex = "\\begin{aligned}\nx^2\n=\nx\\cdot x\\\\\ny&=2\n\\end{aligned}"
        expected = ('<details>\n<summary>Answer</summary>\n\n<div align="center">\n\n'
                    '$`\\displaystyle \\begin{aligned} x^2 = x\\cdot x\\\\ y&=2 \\end{aligned}`$\n\n</div>\n\n</details>')
        self.assertEqual(github_markdown(wrap(tex)), expected)
        for invalid in ("x=1 % comment\ny=2", r"x=1\\% comment", "x=`symbol`"):
            with self.subTest(tex=invalid), self.assertRaisesRegex(ValueError, "comments|backticks"):
                github_markdown(wrap(invalid))
        escaped = r"p=50\%"
        self.assertIn("$`\\displaystyle " + escaped + "`$", github_markdown(wrap(escaped)))
        self.assertEqual(github_markdown("$$\nx=1 % comment\n$$"), "```math\nx=1 % comment\n```")

    def test_github_details_without_display_math_stay_unchanged(self):
        source = ("```math\nx=1\n```\n\n"
                  "<details>\n<summary>Only inline</summary>\n\n$x$. "
                  "`<details>` and `</details>` are examples.\n\n</details>\n\n"
                  "<!-- <details> -->\n$x$.\n\n```math\nx=2\n```\n<!-- </details> -->")
        self.assertEqual(github_markdown(source), source)

    def test_github_math_rejects_unsupported_phantom(self):
        for source in (r"The root: $\sqrt{\phantom{9}}$.", "$$\n\\sqrt{\\phantom{9}}\n$$"):
            with self.assertRaisesRegex(ValueError, "phantom"):
                github_markdown(source)
        code = "```tex\n\\phantom{9}\n```"
        self.assertEqual(github_markdown(code), code)

    def test_github_inline_math_after_hyphenated_word(self):
        with self.assertRaisesRegex(ValueError, "word boundary"):
            github_markdown("The world-$x$ derivative.")
        for text in ("Along the world axis $x$.", "Example: `world-$x$`"):
            self.assertEqual(github_markdown(text), text)

    def test_github_cross_product_subscripts_do_not_become_emphasis(self):
        source = r"The pose gives $E=[t]_\times R$. Its action is $[t]_\times a=t\times a$."
        expected = r"The pose gives $`E=[t]_\times R`$. Its action is $`[t]_\times a=t\times a`$."
        for braced in (False, True):
            before = source.replace(r"_\times", r"_{\times}") if braced else source
            after = expected.replace(r"_\times", r"_{\times}") if braced else expected
            self.assertEqual(github_markdown(before), after)
            self.assertEqual(github_markdown(after), after)
        code = f"```tex\n{source}\n```"
        self.assertEqual(github_markdown(code), code)
        self.assertEqual(github_markdown(f"Example: `{source}`"), f"Example: `{source}`")

    def test_github_inline_matrices_require_display_math(self):
        # This source was valid TeX but remained literal text in GitHub Preview.
        matrix = r"B_0=\begin{bmatrix}1&-1\\2&-2\end{bmatrix}"
        for environment in ("matrix", "bmatrix", "pmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix", "array"):
            source = matrix.replace("bmatrix", environment)
            with self.subTest(environment=environment), self.assertRaisesRegex(ValueError, "display math"):
                github_markdown(f"The matrix ${source}$ maps a direction to zero.")
        with self.assertRaisesRegex(ValueError, "display math"):
            github_markdown(f"<details>\n<summary>Answer</summary>\n\n${matrix}$\n\n</details>")
        display = f"Before.\n\n$$\n{matrix}\n$$\n\nAfter."
        self.assertEqual(github_markdown(display), f"Before.\n\n```math\n{matrix}\n```\n\nAfter.")
        for source in (f"Example: `${matrix}$`", f"```tex\n${matrix}$\n```", r"A row vector $[a,b]$."):
            self.assertEqual(github_markdown(source), source)

    def test_github_inline_math_rejects_glued_ranges_and_suffixes(self):
        for dash in ("-", "–", "—"):
            with self.subTest(dash=dash), self.assertRaisesRegex(ValueError, "dash between inline formulas"):
                github_markdown(f"The interval is $1.911${dash}$2.098$ m.")
        for suffix in ("th", "й", "meters"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "word boundary after inline math"):
                github_markdown(f"The $n${suffix} value.")

    def test_github_inline_math_boundaries_preserve_safe_prose_and_code(self):
        examples = (
            "The interval is $1.911$ – $2.098$ m.",
            "The difference is $a-b$.",
            "The index is $n$, and the next is $n+1$.",
            r"The literal price is \$5th, not a formula.",
            r"A dollar within math: $\text{\$}n$.",
            "Example: `$1.911$–$2.098$` and `$n$th`.",
            "Example: ``$n$th and `nested` code``.",
            "$n$`code`th",  # The code span separates the formula and suffix.
            "```python\ntext = '$1.911$–$2.098$ and $n$th'\n```",
            "~~~text\n$n$th\n~~~",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertEqual(github_markdown(text), text)
        self.assertEqual(github_markdown("$$n$$"), "```math\nn\n```")

    def test_all_notebook_prose_passes_github_math_validation(self):
        for language in ("ru", "en"):
            for chapter, numbers in CHAPTERS.items():
                for number in numbers:
                    source = ROOT / "notebooks" / language / f"{chapter}-{number:02}.ipynb"
                    notebook = nbformat.read(source, as_version=4)
                    for index, cell in enumerate(notebook.cells):
                        if cell.cell_type == "markdown":
                            with self.subTest(source=str(source), cell=index):
                                github_markdown(cell.source)

    def test_github_math_rejects_unsupported_operatorname(self):
        for source in (r"The diagonal: $\operatorname{diag}(4,1)$.",
                       "$$\n\\operatorname{diag}(4,1)\n$$"):
            with self.assertRaisesRegex(ValueError, "operatorname"):
                github_markdown(source)
        code = "```tex\n\\operatorname{diag}(4,1)\n```"
        self.assertEqual(github_markdown(code), code)
        supported = r"The diagonal: $\mathrm{diag}(4,1)$."
        self.assertEqual(github_markdown(supported), supported)

    def test_every_display_formula_is_exported_without_changing_tex(self):
        for language in ("ru", "en"):
            for chapter, numbers in CHAPTERS.items():
                for lesson in numbers:
                    with self.subTest(language=language, chapter=chapter, lesson=lesson):
                        nb = nbformat.read(ROOT/"notebooks"/language/f"{chapter}-{lesson:02}.ipynb", as_version=4)
                        formulas = []
                        for cell in nb.cells:
                            if cell.cell_type == "markdown":
                                # Notebook display math can occupy one line or
                                # several; both must survive the GitHub export.
                                formulas.extend(re.findall(r"(?ms)^[ \t]*\$\$(.*?)\$\$[ \t]*$", cell.source))
                        exported = markdown_target(language, lesson, chapter).read_text(encoding="utf-8")
                        protected = r"(?ms)^```math\n(.*?)\n```$|^\$`\\displaystyle ([^\n]+)`\$$"
                        rendered_formulas = [fenced or isolated for fenced, isolated in re.findall(protected, exported)]
                        normalized = lambda items: [re.sub(r"\s+", " ", item).strip() for item in items]
                        self.assertEqual(normalized(rendered_formulas), normalized(formulas))
                        self.assertNotRegex(exported, r"(?m)^\$\$$")

    def test_notebooks_executed_and_translations_structurally_match(self):
        for chapter, numbers in CHAPTERS.items():
            for lesson in numbers:
                with self.subTest(chapter=chapter, lesson=lesson):
                    notebooks = []
                    for language in ("ru", "en"):
                        path = ROOT / "notebooks" / language / f"{chapter}-{lesson:02}.ipynb"
                        nb = nbformat.read(path, as_version=4)
                        nbformat.validate(nb)
                        images = 0
                        for index, cell in enumerate(nb.cells):
                            if cell.cell_type == "code":
                                self.assertIsNotNone(cell.execution_count, f"{path}, cell {index}")
                                for output in cell.outputs:
                                    self.assertNotEqual(output.output_type, "error", f"{path}, cell {index}")
                                    images += "image/png" in output.get("data", {})
                        if chapter == "lesson":
                            self.assertGreaterEqual(images, 2)
                        notebooks.append(nb)
                    self.assertEqual([c.cell_type for c in notebooks[0].cells], [c.cell_type for c in notebooks[1].cells])

    def test_preparation_and_camera_illustrations_are_exported(self):
        # P01/P03 explain a visible ruler or image array. C01–C06 have a
        # numerical illustration and a photographic comparison. P02/C07 may
        # teach through script output and saved records, without a plot quota.
        minimum_images = {("prep", 1): 1, ("prep", 3): 1,
                          **{("camera", number): 2 for number in range(1, 7)}}
        for language in ("ru", "en"):
            for chapter in ("prep", "camera"):
                for lesson in CHAPTERS[chapter]:
                    with self.subTest(language=language, chapter=chapter, lesson=lesson):
                        source = ROOT / "notebooks" / language / f"{chapter}-{lesson:02}.ipynb"
                        notebook = nbformat.read(source, as_version=4)
                        images = sum("image/png" in output.get("data", {})
                                     for cell in notebook.cells if cell.cell_type == "code"
                                     for output in cell.outputs)
                        self.assertGreaterEqual(images, minimum_images.get((chapter, lesson), 0))
                        target = markdown_target(language, lesson, chapter)
                        text = target.read_text(encoding="utf-8")
                        paths = re.findall(r"!\[[^\]]*\]\((\.\./\.\./assets/"
                                           + re.escape(f"{chapter}{lesson}/{language}/")
                                           + r"figure-\d+\.png)\)", text)
                        self.assertEqual(len(paths), images)
                        for path in paths:
                            self.assertTrue((target.parent / path).is_file(), f"{target}: {path}")

    def test_local_links_and_exported_figures(self):
        files = [ROOT/"README.md", ROOT/"README_ru.md", *sorted((ROOT/"lessons").glob("*/*.md"))]
        for path in files:
            text = path.read_text(encoding="utf-8")
            for destination in re.findall(r"\]\(([^\s)]+)\)", text):
                if re.match(r"https?://|#|mailto:", destination):
                    continue
                target = destination.split("#", 1)[0]
                self.assertTrue((path.parent/target).exists(), f"{path}: {destination}")
            self.assertNotIn("application/vnd.jupyter.widget-view", text)
        for language in ("ru", "en"):
            for lesson in PUBLISHED_LESSONS:
                self.assertGreaterEqual(len(list((ROOT/"assets"/f"lesson{lesson}"/language).glob("figure-*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
