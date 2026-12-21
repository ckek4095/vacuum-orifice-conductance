from math import exp, hypot, log, log10, pi, sqrt
from random import Random
from time import perf_counter

from graphs import curve, heatmap, table, write_results


V1, V2 = 1e-3, 5e-4
T, m, k = 300, 6.6e-26, 1.380649e-23
A_star = 1e-8
v = sqrt(8 * k * T / (pi * m))
C_star = A_star * v / 4
p_star, t_star = 1e20 * k * T, V1 / C_star
sigma = 0.001
ratio = V1 / V2
p0 = (1, 0.1)
time = list(range(0, 4001, 20))
tau = [t / t_star for t in time]
base = (1, 1)
short = 21
limits = (log(0.3), log(3))
starts = [(1, 1), (0.32, 0.32), (0.32, 2.9), (2.9, 0.32), (2.9, 2.9)]
rng = Random(42)


def matrix(a, b):
    return (-a, a), (ratio * a, -ratio * (a + b))


def rhs(B, p):
    (a, b), (c, d) = B
    return a * p[0] + b * p[1], c * p[0] + d * p[1]


def rk4(B, times, initial):
    result = [initial]
    for left, right in zip(times, times[1:]):
        h = right - left
        p = result[-1]
        k1 = rhs(B, p)
        k2 = rhs(B, tuple(x + h * y / 2 for x, y in zip(p, k1)))
        k3 = rhs(B, tuple(x + h * y / 2 for x, y in zip(p, k2)))
        k4 = rhs(B, tuple(x + h * y for x, y in zip(p, k3)))
        result.append(tuple(x + h * (a + 2*b + 2*c + d) / 6
                            for x, a, b, c, d in zip(p, k1, k2, k3, k4)))
    return result


def exact(a, b, times, initial):
    if a == b == 0:
        return [initial] * len(times)
    B = matrix(a, b)
    gap = hypot(B[0][0] - B[1][1], 2 * a * sqrt(ratio))
    fast = (B[0][0] + B[1][1] - gap) / 2
    slow = ratio * a * b / fast
    u, w = initial
    du, dw = rhs(B, initial)
    q1, q2 = (du - fast * u) / gap, (dw - fast * w) / gap
    result = []
    for t in times:
        f, s = exp(fast * t), exp(slow * t)
        result.append((f * u + (s - f) * q1, f * w + (s - f) * q2))
    return result


def observes(clean, noise=sigma):
    return [clean[0]] + [(p1 + rng.gauss(0, noise), p2 + rng.gauss(0, noise))
                         for p1, p2 in clean[1:]]


def values(p, sensors):
    return [row[i] for row in p[1:] for i in sensors]


def sensitivity(a, b, times, initial):
    h = 1e-4
    first = zip(exact(a * exp(h), b, times, initial),
                exact(a * exp(-h), b, times, initial))
    second = zip(exact(a, b * exp(h), times, initial),
                 exact(a, b * exp(-h), times, initial))
    return [[tuple((p - q) / (2 * h) for p, q in zip(up, down))
             for up, down in pairs] for pairs in (first, second)]


def gram(x, y):
    return (sum(a*a for a in x), sum(a*b for a, b in zip(x, y)),
            sum(b*b for b in y))


def fit(data, sensors, initial=p0, noise=sigma, speed=1):
    times = tau[:len(data)]
    observed = values(data, sensors)

    def residual(a, b):
        return [(p - y) / noise for p, y in
                zip(values(exact(a * speed, b * speed, times, initial), sensors), observed)]

    best_error = float("inf")
    for start in starts:
        x, y = map(log, start)
        r = residual(*start)
        error = sum(z*z for z in r)
        for _ in range(40):
            a, b = exp(x), exp(y)
            da, db = sensitivity(a * speed, b * speed, times, initial)
            j1, j2 = values(da, sensors), values(db, sensors)
            aa, ab, bb = gram(j1, j2)
            g1 = noise * sum(j*z for j, z in zip(j1, r))
            g2 = noise * sum(j*z for j, z in zip(j2, r))
            det = aa*bb - ab*ab
            dx, dy = (ab*g2 - bb*g1) / det, (ab*g1 - aa*g2) / det
            low, high = limits
            if (x == low and dx < 0) or (x == high and dx > 0):
                dx, dy = 0, -g2 / bb
            if (y == low and dy < 0) or (y == high and dy > 0):
                dx, dy = -g1 / aa, 0
            step = 1
            while step >= 1e-6:
                xx = min(high, max(low, x + step * dx))
                yy = min(high, max(low, y + step * dy))
                if hypot(xx - x, yy - y) < 1e-9:
                    break
                trial = residual(exp(xx), exp(yy))
                trial_error = sum(z*z for z in trial)
                if trial_error < error:
                    break
                step /= 2
            if step < 1e-6 or hypot(xx - x, yy - y) < 1e-9:
                break
            x, y, r, error = xx, yy, trial, trial_error
        if error < best_error:
            best, best_error = (exp(x), exp(y)), error
    return best, best_error


def errors(predicted, clean):
    return [p_star * sqrt(sum((p[i] - q[i])**2 for p, q in zip(predicted, clean))
                          / len(clean)) for i in (0, 1)]


def max_error(first, second):
    return max(abs(a - b) for p, q in zip(first, second) for a, b in zip(p, q))


def checks():
    rows = []
    for areas in (base, (0.3, 3), (3, 0.3), (3, 3)):
        B = matrix(*areas)
        ref = exact(*areas, tau, p0)
        run = rk4(B, tau, p0)
        fine_times = [t / t_star for t in range(0, 4001, 10)]
        coarse = max_error(run, ref)
        fine = max_error(rk4(B, fine_times, p0)[::2], ref)
        assert fine < coarse / 10
        assert min(min(row) for row in run + ref) >= 0
        balance = []
        for p in run:
            dp1, dp2 = rhs(B, p)
            balance.append(abs(V1*dp1 + V2*dp2 + V1*areas[1]*p[1]))
        assert max(balance) < 1e-16
        rows.append([*areas, f"{p_star*coarse:.3g}", f"{p_star*fine:.3g}",
                     f"{coarse/fine:.2f}", f"{p_star/t_star*max(balance):.2e}"])
    closed = rk4(matrix(1, 0), tau, p0)
    assert max(abs(V1*p + V2*q - V1*p0[0] - V2*p0[1]) for p, q in closed) < 1e-15
    delta = [abs(p - q - (p0[0] - p0[1]) * exp(-(1 + ratio)*t))
             for (p, q), t in zip(closed, tau)]
    isolated = rk4(matrix(0, 1), tau, p0)
    limit = [(p0[0], p0[1] * exp(-ratio*t)) for t in tau]
    assert max(delta) < 2e-6
    assert max_error(isolated, limit) < 2e-6
    return rows


def cost(method, times):
    start = perf_counter()
    for _ in range(100):
        method(times)
    return 1000 * (perf_counter() - start) / 100


B = matrix(*base)
n_total = 1e20 * (V1*p0[0] + V2*p0[1])
n_max = [n_total / volume for volume in (V1, V2)]
d = 3.5e-10
paths = [1 / (sqrt(2) * pi * d*d*n) for n in n_max]
d_min, d_max = [2 * sqrt(a * A_star / pi) for a in (0.3, 3)]
check_rows = checks()
figures = [
    "<h2>Модель и проверки</h2>"
    "<p>B = [−C₁₂/V₁, C₁₂/V₁; C₁₂/V₂, −(C₁₂+Cₒ)/V₂]. "
    "Строки получаются делением каждого уравнения баланса на объём своего сосуда. "
    "Для P = p/p* и τ = t/t* матрица равна t*B. В решении через exp(Bt) "
    "использованы два собственных значения матрицы размером 2 × 2.</p>"
    f"<p>p* = {p_star:.6g} Па, C* = {C_star:.6g} м³/с, t* = {t_star:.2f} с. "
    f"Базовая B в с⁻¹: [{B[0][0]/t_star:.4g}, {B[0][1]/t_star:.4g}; "
    f"{B[1][0]/t_star:.4g}, {B[1][1]/t_star:.4g}].</p>"
    f"<p>N(0) = {n_total:.3g}. Из Nᵢ ≤ N(0) следует nᵢ ≤ N(0)/Vᵢ. "
    f"Верхние оценки n₁ и n₂ равны {n_max[0]:.3g} и {n_max[1]:.3g} м⁻³. "
    "По λ = 1/(√2 πd²n) нижние оценки свободного пробега "
    f"равны {paths[0]*1000:.2f} и {paths[1]*1000:.2f} мм. "
    f"Диаметры круглых отверстий {d_min*1e6:.1f}–{d_max*1e6:.1f} мкм, "
    f"dₘₐₓ/λₘᵢₙ ≤ {d_max/min(paths):.3g}. Для тонкой перегородки во всём "
    f"диапазоне требуется толщина ≪ {d_min*1e6:.1f} мкм. "
    "Численное значение толщины в условии отсутствует.</p>"
    "<p>Давления неотрицательны. При Cₒ = 0 сохраняется V₁p₁ + V₂p₂ и "
    "p₁ − p₂ убывает экспоненциально. При C₁₂ = 0 первое давление "
    "постоянно, а второе убывает экспоненциально. Все проверки прошли.</p>",
    table(["A₁₂/A*", "Aₒ/A*", "Ошибка RK4, 20 с, Па", "Ошибка RK4, 10 с, Па",
           "Отношение ошибок", "Ошибка баланса, Па·м³/с"], check_rows),
    "<h2>Восстановление площадей</h2>"
    "<p>Минимизируется χ² = Σ[(pмодель − pизм)/σₚ]². "
    "Метод Гаусса — Ньютона запускается из пяти точек в логарифмах площадей. "
    "На каждое из двух давлений при t &gt; 0 добавлен независимый нормальный "
    "шум σₚ = 0.001p*. Шаг измерений 20 с, начальные давления заданы точно. "
    "В каждой строке RMSE рассчитана по всей чистой траектории до 4000 с.</p>",
]

rows = []
ratio_curves = []
sensor_sets = [("p₁ и p₂", (0, 1)), ("p₁", (0,)), ("p₂", (1,))]
cases = [base, (0.4, 2.5), (2.5, 0.4)]
for areas in cases:
    clean = exact(*areas, tau, p0)
    measured = observes(clean)
    for label, sensors in sensor_sets:
        for n in (short, len(time)):
            start = perf_counter()
            estimate, chi2 = fit(measured[:n], sensors)
            ms = (perf_counter() - start) * 1000
            predicted = exact(*estimate, tau, p0)
            bias = [100 * (e / a - 1) for e, a in zip(estimate, areas)]
            rmse1, rmse2 = errors(predicted, clean)
            rows.append([f"{areas[0]:g} / {areas[1]:g}", label, time[n-1],
                         f"{estimate[0]:.5f}", f"{estimate[1]:.5f}",
                         f"{bias[0]:+.3f}", f"{bias[1]:+.3f}", f"{rmse1:.3g}",
                         f"{rmse2:.3g}", f"{chi2/((n-1)*len(sensors)):.3f}", f"{ms:.2f}"])
            if len(sensors) == 2 and n == len(time):
                ratio_curves.append(predicted)
                if areas == base:
                    base_estimate, base_data, base_fit = estimate, measured, predicted

figures.append(table(["Истинные A₁₂ / Aₒ в A*", "Датчики", "Запись, с",
                      "A₁₂/A*", "Aₒ/A*", "Ошибка A₁₂, %", "Ошибка Aₒ, %",
                      "RMSE p₁, Па", "RMSE p₂, Па", "χ² на отсчёт", "Подгонка, мс"], rows))
figures.append(curve("Базовый опыт", time, "Давление, Па",
                     [(f"p{i+1}, {label}", [p_star*p[i] for p in trace], color, style)
                      for i, color in enumerate(("#1463a4", "#a74426"))
                      for label, trace, style in (("модель", base_fit, "line"),
                                                 ("измерения", base_data, "dots"))]))
figures.append(curve("Невязки базового опыта", time[1:], "pмодель − pизм, Па",
                     [(label, [p_star*(p[i] - q[i]) for p, q in zip(base_fit[1:], base_data[1:])],
                       color, "line") for i, (label, color) in
                      enumerate((("p₁", "#1463a4"), ("p₂", "#a74426")))]))

figures.append(curve("Восстановленные давления при разных C₁₂/Cₒ", time, "Давление, Па",
                     [(f"p{i+1}, C₁₂/Cₒ = {a/b:g}", [p_star*p[i] for p in trace], color, style)
                      for (a, b), trace, color in zip(cases, ratio_curves,
                                                      ("#1463a4", "#a74426", "#327345"))
                      for i, style in enumerate(("line", "dash"))]))
figures.append("<p>При C₁₂/Cₒ = 0.16 во втором сосуде сохраняется низкое давление, "
               "потому что газ уходит в вакуум быстрее, чем поступает из первого. "
               "При C₁₂/Cₒ = 6.25 давления сначала сближаются, а затем медленно падают "
               "вместе. Для различения режимов полезно измерять оба давления и "
               "захватывать как начальное выравнивание, так и дальнейший спад.</p>")

grid = [0.3 + i * 2.7 / 30 for i in range(31)]
maps = []
for label, sensors in sensor_sets:
    for n in (short, len(time)):
        observed = values(base_data[:n], sensors)
        landscape = []
        for b in grid:
            row = []
            for a in grid:
                p = values(exact(a, b, tau[:n], p0), sensors)
                row.append(log10(sum(((x-y)/sigma)**2 for x, y in zip(p, observed)) / len(p)))
            landscape.append(row)
        maps.append((f"{label}, {time[n-1]} с", landscape))
lo = min(min(map(min, z)) for _, z in maps)
hi = max(max(map(max, z)) for _, z in maps)
figures.append("<h2>Карты невязки</h2><p>Общая шкала log₁₀(χ² на отсчёт). "
               "Крест отмечает истинные площади. Вытянутая область низкой невязки "
               "показывает, какие сочетания площадей трудно различить по этим отсчётам.</p>")
figures.append('<div class="maps">' + "".join(heatmap(title, grid, z, lo, hi, base)
                                             for title, z in maps) + "</div>")

da, db = sensitivity(*base, tau, p0)
figures.append(curve("Чувствительность давлений к площадям", time, "∂p/∂ ln(A/A*), Па",
                     [(f"p{i+1}, {label}", [p_star*p[i] for p in j], color, style)
                      for label, j, color in (("A₁₂", da, "#1463a4"), ("Aₒ", db, "#a74426"))
                      for i, style in enumerate(("line", "dash"))]))
lengths = list(range(6, len(time) + 1, 5))
weak = []
for (label, sensors), color in zip(sensor_sets, ("#1463a4", "#a74426", "#327345")):
    curve_points = []
    for n in lengths:
        aa, ab, bb = gram(values(da[:n], sensors), values(db[:n], sensors))
        largest = (aa + bb + hypot(aa - bb, 2*ab)) / 2
        smallest = (aa*bb - ab*ab) / largest
        curve_points.append(sqrt(smallest) / sigma)
    weak.append((label, curve_points, color, "line"))
figures.append(curve("Чувствительность в зависимости от длины записи",
                     [time[n-1] for n in lengths], "Минимальное сингулярное число J/σ", weak,
                     "Длина записи, с"))
figures.append("<p>Малое сингулярное число означает, что есть направление изменения "
               "двух площадей, слабо влияющее на запись. Для базового опыта запись p₁ до "
               "400 с даёт самую слабую чувствительность из рассмотренных вариантов. "
               "На этой записи особенно возрастает ошибка оценки площади выхода.</p>")
figures.append(table(["Датчики", "400 с", "4000 с"],
                     [[label, f"{points[lengths.index(short)]:.3g}", f"{points[-1]:.3g}"]
                      for label, points, _, _ in weak]))

error_grid = [0.3 + i * 2.7 / 10 for i in range(11)]
error_maps = [[], []]
for b in error_grid:
    error_rows = [[], []]
    for a in error_grid:
        clean = exact(a, b, tau, p0)
        estimate, _ = fit(observes(clean), (0, 1))
        for i, truth in enumerate((a, b)):
            error_rows[i].append(100 * abs(estimate[i] / truth - 1))
    for chart, row in zip(error_maps, error_rows):
        chart.append(row)
top = max(max(map(max, z)) for z in error_maps)
figures.append("<h2>Карты ошибок площадей</h2><p>Абсолютная относительная ошибка в %, "
               "два датчика и 4000 с. Каждая ячейка соответствует одному шумному опыту.</p>")
figures.append('<div class="maps">' + "".join(
    heatmap(f"Ошибка {label}, %", error_grid, z, 0, top)
    for label, z in zip(("A₁₂", "Aₒ"), error_maps)) + "</div>")

new_p0 = (0.55, 0.8)
new_clean = exact(*base, tau, new_p0)
new_data = observes(new_clean)
new_fit = exact(*base_estimate, tau, new_p0)
figures.append("<h2>Перенос на новую начальную зарядку</h2>"
               "<p>Новые начальные давления равны 0.55p* и 0.8p*. "
               "Для прогноза взяты площади из базового опыта.</p>")
figures.append(table(["С чем сравнивается прогноз", "RMSE p₁, Па", "RMSE p₂, Па"],
                     [[label, *(f"{value:.3g}" for value in errors(new_fit, data))]
                      for label, data in (("Точная траектория", new_clean), ("Новые измерения", new_data))]))
figures.append(curve("Независимый опыт", time, "Давление, Па",
                     [(f"p{i+1}, {label}", [p_star*p[i] for p in trace], color, style)
                      for i, color in enumerate(("#1463a4", "#a74426"))
                      for label, trace, style in (("прогноз", new_fit, "line"),
                                                 ("измерения", new_data, "dots"))]))

hot = 315
speed = sqrt(hot / T)
hot_p0 = tuple(p * hot / T for p in p0)
hot_sigma = sigma * hot / T
hot_data = observes(exact(speed, speed, tau, hot_p0), hot_sigma)
hot_correct, _ = fit(hot_data, (0, 1), hot_p0, hot_sigma, speed)
hot_wrong, _ = fit(hot_data, (0, 1), hot_p0, hot_sigma)
figures.append("<h2>Ошибка температуры</h2>"
               "<p>Одна запись при 315 К подгоняется с температурами 315 К и 300 К. "
               "В обоих расчётах используются те же известные начальные давления. "
               "Так как C ∝ A√T, при 300 К для той же проводимости оценка площади "
               f"вырастает в √(315/300) = {speed:.6f} раза "
               f"(+{100*(speed-1):.3f} %). Это систематическое смещение модели.</p>")
figures.append(table(["T в модели, К", "A₁₂/A*", "Aₒ/A*"],
                     [[temp, *(f"{a:.6f}" for a in estimate)]
                      for temp, estimate in ((hot, hot_correct), (T, hot_wrong))]))
figures.append("<h2>Стоимость расчёта</h2><p>Среднее из 100 прогонов одного "
               "расчёта траектории. Время подгонки с пятью стартами приведено выше.</p>")
figures.append(table(["Отсчёты", "RK4, мс", "Матричная экспонента, мс"],
                     [[len(times), f"{cost(lambda ts: rk4(B, ts, p0), times):.3f}",
                       f"{cost(lambda ts: exact(*base, ts, p0), times):.3f}"]
                      for times in (tau[:short], tau)]))

path = write_results(figures)
print(f"Базовая B, с⁻¹: {tuple(tuple(x/t_star for x in row) for row in B)}")
print(f"C₁₂ = {base_estimate[0]*C_star:.6g}, Cₒ = {base_estimate[1]*C_star:.6g} м³/с")
print(f"A₁₂ = {base_estimate[0]*A_star:.6g}, Aₒ = {base_estimate[1]*A_star:.6g} м²")
print(f"Графики и результаты: {path}")
