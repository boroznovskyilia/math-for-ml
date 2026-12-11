# Спринт 01 · Поиск похожих слов

На первых 50 000 словах GloVe 6B 100d поиск по косинусу и FAISS вернули одинаковые top-10 для всех десяти запросов. Из 20 аналогий модель решила 18. Ниже приведены результаты поиска, замеры времени и [график отображения стран и столиц](figures/country_capitals.png).

## 1. Векторные операции

Пять тестовых случаев проверяют три нормы, косинусное сходство и матрицу попарных косинусных расстояний. Эталоны — `numpy.linalg.norm` для норм, `1 - cdist(..., metric="cosine")` для сходства и `cdist(..., metric="cosine")` для расстояний. Абсолютный допуск — `1e-9`, относительный — 0. [Тесты и бенчмарк](../../tests/test_vectors.py)

Бенчмарк вычисляет миллион расстояний для 1000 векторов **по 1000 признаков**. Входные данные получены через `np.random.default_rng(42).standard_normal((1000, 1000))`. Обе реализации нормализуют строки и сверяются со SciPy до начала замера.

| Реализация | Медиана пяти запусков после прогрева, мс |
| --- | ---: |
| Матричный расчёт NumPy | 4,70 |
| Двойной цикл Python | 781,01 |

## 2. Соседи

Для каждого из десяти слов выбраны пять ближайших соседей среди остальных 49 999 слов.

| Слово | Топ-5 по косинусу | Топ-5 по евклидову расстоянию |
| --- | --- | --- |
| good | better, sure, really, kind, very | better, sure, kind, way, really |
| embedding | planar, symmetric, algebraic, isomorphic, graph | multiplicity, characterizes, generalization, characterizing, templates |
| apple | microsoft, ibm, intel, software, dell | microsoft, dell, ibm, intel, pc |
| river | rivers, creek, lake, valley, danube | rivers, creek, lake, danube, valley |
| king | prince, queen, son, brother, monarch | prince, queen, monarch, brother, uncle |
| music | musical, songs, dance, pop, recording | musical, dance, songs, pop, recording |
| doctor | physician, nurse, dr., doctors, patient | physician, nurse, patient, dentist, dr. |
| computer | computers, software, technology, pc, hardware | computers, software, technology, hardware, pc |
| pickle | pickles, pear, cranberry, dill, cucumber | pickles, relish, pear, dill, cranberry |
| run | running, runs, ran, out, go | running, runs, ran, allowed, went |

Для пяти запросов ниже A вошёл только в косинусный топ-5, B — только в евклидов. В столбцах с двумя числами первым идёт значение для A. Нормы и расстояния округлены до трёх знаков.

| Запрос (норма) | A | B | Нормы A / B | Косинус A / B | Евклидово расстояние A / B |
| --- | --- | --- | ---: | ---: | ---: |
| good (5,750) | very | way | 5,807 / 5,288 | 0,826 / 0,822 | 3,409 / 3,327 |
| embedding (4,613) | planar | multiplicity | 5,271 / 4,045 | 0,532 / 0,444 | 4,813 / 4,592 |
| apple (5,992) | software | pc | 6,483 / 6,031 | 0,678 / 0,668 | 5,029 / 4,900 |
| king (6,118) | son | uncle | 6,067 / 4,889 | 0,702 / 0,661 | 4,703 / 4,669 |
| doctor (5,426) | doctors | dentist | 6,095 / 4,454 | 0,708 / 0,645 | 4,445 / 4,256 |

Во всех пяти строках направление A ближе к запросу, а евклидово расстояние меньше у B. Косинус использует нормированные векторы. Квадрат евклидова расстояния равен r² + s² − 2rs·cos θ, где r и s — длины векторов, θ — угол между ними. Например, у king нормы son и king почти совпадают, но сочетание длины и угла даёт меньшее расстояние до uncle.

## 3. Аналогии и отображение в 2D

**Точность — 18 из 20 (90%).** Для запроса `a − b + c` выбиралось ближайшее по косинусу слово после исключения трёх исходных. Засчитывалось точное совпадение с ожидаемым словом. Ошибок было две:

| Запрос | Ожидалось | Ответ модели |
| --- | --- | --- |
| yen − japan + india | rupee | rupees |
| ruble − russia + japan | yen | peso |

Для каждой из [50 пар](country_capitals.csv) в матрицу `X` записаны два 100-мерных вектора — страна и столица. Цели `Y` — долгота и широта в градусах. Для страны взят геометрический центр всех её полигонов на сфере с учётом их площади, для столицы — координаты города. Например, Французская Гвиана смещает центр Франции в Атлантический океан. [Границы стран](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_50m_admin_0_countries.geojson), [координаты городов](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-populated-places/)

МНК подбирает одну матрицу `W` размера `100 × 2`. На графике показаны предсказания `X @ W` для тех же 100 слов, по которым подбирались веса.

![Отображение 50 стран и их столиц по долготе и широте](figures/country_capitals.png)

## 4. Сверка с FAISS

Для каждого из десяти слов из части 2 сравнивались индексы всех десяти соседей в порядке убывания косинусного сходства. Полное совпадение с `faiss.IndexFlatIP` получено для **10 из 10 запросов (100%)**.

| Поиск по 50 000 нормированных векторов | Среднее время запроса, мс |
| --- | ---: |
| NumPy, скалярные произведения и сортировка | 2,535 |
| FAISS IndexFlatIP | 0,286 |

Время измерено на слове `good` по 100 повторам после одного прогрева. В обеих строках замерен готовый top-10 с исключением исходного слова. Нормализация словаря и построение индекса выполнены до запуска таймера. На этой машине FAISS оказался примерно в 8,9 раза быстрее.

## Воспроизведение

Из корня проекта выполни команду ниже. Она запускает тесты и оба ноутбука, печатает числа для разбора соседей, сверяет top-10 и сохраняет повторно построенный график в `build/s01/country_capitals.png`. При первом запуске Gensim загружает модель `glove-wiki-gigaword-100` (около 128 МиБ).

Измерения в этом отчёте получены на arm64 с Python 3.12.12, NumPy 2.4.2, SciPy 1.17.1, Gensim 4.4.0, FAISS CPU 1.13.2 и pandas 3.1.2. Версии пакетов берутся из [uv.lock](../../uv.lock). Время зависит от машины и её нагрузки.

<details>
<summary>Команда для воспроизведения всего спринта</summary>

```sh
uv run --locked pytest -q -s && MPLBACKEND=Agg uv run --locked ipython -c '
%run sprints/s01/02_neighbours.ipynb
%run sprints/s01/03_analogies.ipynb

out = Path("build/s01")
out.mkdir(parents=True, exist_ok=True)
plt.savefig(out / "country_capitals.png", bbox_inches="tight")

for word in ("good", "embedding", "apple", "king", "doctor"):
    cos, eu = results[word]["cosine"], results[word]["euclidean"]
    for top, other in ((cos, eu), (eu, cos)):
        neighbour = next(w for w in top if w not in other)
        a, b = model[word], model[neighbour]
        print(word, neighbour, np.linalg.norm(a), np.linalg.norm(b),
              model.similarity(word, neighbour), np.linalg.norm(a - b))

def faiss_top(i):
    ids = index.search(X[i:i+1], 11)[1][0]
    return ids[ids != i][:10]

matched = 0
for word in results:
    i = model.key_to_index[word]
    matched += np.array_equal(faiss_top(i), search_top(X[i], i))
print(f"Совпали все 10 позиций: {matched}/{len(results)}")
assert matched == len(results)

i = model.key_to_index["good"]
for name, query in [("NumPy", lambda: search_top(X[i], i)), ("FAISS", lambda: faiss_top(i))]:
    query()
    seconds = timeit(query, number=100)
    print(f"{name}, готовый top-10: {1000 * seconds / 100:.3f} мс")
'
```

</details>
