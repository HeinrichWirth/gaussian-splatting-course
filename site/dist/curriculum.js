// The same lesson numbers identify notebooks, exported text, and browser routes.
export const blocks = [
  {number: 1, lessons: [1, 2, 3, 4, 5],
    title: {ru: 'Как из гауссиан получается изображение', en: 'How Gaussians become an image'},
    short: {ru: 'Форма и цвет', en: 'Shape and color'},
    description: {ru: 'От одного колокола до картинки, собранной вручную.', en: 'From one bell curve to an image assembled by hand.'}},
  {number: 2, lessons: [6, 7, 8, 9],
    title: {ru: 'Как гауссианы учатся', en: 'How Gaussians learn'},
    short: {ru: 'Обучение', en: 'Learning'},
    description: {ru: 'Ошибка показывает расхождение, градиент задаёт направление. Пятна постепенно складываются в образец.', en: 'The loss measures the mismatch; the gradient gives a direction. The spots gradually take the shape of the target.'}},
  {number: 3, lessons: [10, 11, 12, 13, 14, 15],
    title: {ru: 'Как трёхмерная сцена становится картинкой', en: 'How a 3D scene becomes an image'},
    short: {ru: 'Сцена и камера', en: 'Scene and camera'},
    description: {ru: 'Обойдём один эллипсоид с камерой. Как выбрать пиксель для его центра, какой формы получится пятно и что произойдёт, когда одно пятно закроет другое?', en: 'A camera moves around an ellipsoid. Where does its center land, what shape does the footprint take, and what happens when two footprints overlap?'}},
  {number: 4, lessons: [16, 17, 18, 19, 20, 21],
    title: {ru: 'Статическая сцена по фотографиям', en: 'A static scene from photographs'},
    short: {ru: 'Реконструкция', en: 'Reconstruction'},
    description: {ru: 'Сначала известны и камеры, и сама сцена. Затем останутся только фотографии. Один снимок отложим, чтобы увидеть, что получилось с нового ракурса.', en: 'At first both the cameras and the scene are known. Then we work from photographs, keeping one view aside to see what the reconstruction looks like from there.'}},
  {number: 5, lessons: [22, 23, 24, 25, 26],
    title: {ru: 'Когда сцена движется', en: 'When the scene moves'},
    short: {ru: 'Движение', en: 'Motion'},
    description: {ru: 'На двух кадрах пятно оказалось в разных местах. Двигалась камера или само пятно? От двух наблюдений дойдём до сцены, в которой можно менять время и ракурс по отдельности.', en: 'A splat appears in different places in two frames. Did the camera move, or did the splat? Two observations lead to a scene with separate controls for time and viewpoint.'}},
  {number: 6, lessons: [27, 28, 29, 30],
    title: {ru: 'Сколько весит сцена', en: 'How much space a scene takes'},
    short: {ru: 'Размер и скорость', en: 'Size and speed'},
    description: {ru: 'Сохраним одну сцену несколькими способами. Для каждого варианта посчитаем байты, измерим время и посмотрим, какие детали исчезли из кадра.', en: 'The same scene can be stored several ways. For each version we count the bytes, measure the time, and look at which details disappear from the image.'}},
];
export const names = {
  ru: ['Из пятен — в картинку', 'Один колокол', 'Гауссиана на плоскости', 'Поворот и матрица формы', 'Несколько пятен', 'Как измерить ошибку', 'Куда двигать параметр', 'От цепочки к обучению', 'Восстанавливаем картинку'],
  en: ['From splats to an image', 'One bell curve', 'A Gaussian on a plane', 'Rotation and the shape matrix', 'Several splats', 'Measuring the error', 'Which way to move', 'From a chain to learning', 'Reconstructing an image'],
};
export const descriptions = {
  ru: ['Сцена, камера и 192 гауссианы. Что вообще хранится внутри.', 'Центр, ширина и вес. Одна формула — пять простых действий.', 'Два направления, цветная карта и холм. От круга к эллипсу.', 'Свои оси пятна, поворот и четыре числа ковариации.', 'Цвет, прозрачность и порядок. Маленький редактор сцены.', 'Образец, результат и карта различий. От четырёх чисел до ошибки всего изображения.', 'Наклон графика, маленький шаг и слишком большой шаг. Производная на конкретных числах.', 'Каждая операция оставляет след. Правило цепочки, PyTorch и первый цикл обучения.', 'Десятки и сотня гауссиан восстанавливают изображение. Начальные параметры, детали и сохранение сцены.'],
  en: ['A scene, a camera, and 192 Gaussians. What is actually stored.', 'Center, width, and weight. One formula in five simple steps.', 'Two directions, a heatmap, and a hill. From a circle to an ellipse.', 'Local axes, rotation, and the four entries of covariance.', 'Color, opacity, and order. A small scene editor.', 'Target, prediction, and a difference map. From four numbers to a loss for the whole image.', 'A slope, a small step, and a step too far. Derivatives with actual numbers.', 'Every operation leaves a trail. The chain rule, PyTorch, and a first training loop.', 'Dozens to over a hundred Gaussians reconstruct an image. Initialization, detail, and saving the scene.'],
};

const sceneLessons = [
  ['Точка, мир и камера', 'Point, world, and camera',
    'Одна точка в двух системах координат. Сдвиг и поворот по отдельности.', 'One point described in two frames. Translation and rotation, one at a time.'],
  ['От луча до пикселя', 'From a ray to a pixel',
    'Две точки на разной глубине. Откуда в перспективе берётся деление на z.', 'Two points at different depths reveal where division by z comes from.'],
  ['Объёмное пятно', 'A Gaussian in space',
    'Три ширины задают форму. Ось, угол и четыре числа задают поворот.', 'Three widths set the shape. An axis, an angle, and four numbers describe its rotation.'],
  ['След эллипсоида на экране', 'An ellipsoid on the screen',
    'Якобиан переводит небольшое смещение в пиксели. Что происходит вблизи камеры?', 'The Jacobian translates a small displacement into pixels. What happens up close?'],
  ['Как складывается кадр', 'How a frame comes together',
    'Два пятна закрывают друг друга. Сколько света от каждого дойдёт до пикселя?', 'Two splats overlap. How much of each color reaches the pixel?'],
  ['Цвет зависит от ракурса', 'Color changes with the view',
    'Камера обходит пятно. Направление взгляда меняет вклад цветовых коэффициентов.', 'Moving around a splat changes how its color coefficients contribute to the image.'],
  ['Одна сцена, несколько снимков', 'One scene, several views',
    'Из одной камеры виден цвет. Вторая помогает найти глубину.', 'One camera sees the color. A second view helps recover depth.'],
  ['Когда одного пятна мало', 'When one splat is not enough',
    'Клонирование, деление и удаление меняют рисунок и число параметров.', 'Cloning, splitting, and pruning change both the image and the number of parameters.'],
  ['Как ускоряется рендеринг', 'How rendering gets faster',
    'Один кадр двумя способами. Сколько проверок экономит разбиение экрана на плитки?', 'One frame drawn two ways. How many checks disappear when the screen is divided into tiles?'],
  ['От снимков до камер', 'From photographs to cameras',
    'Одна деталь на двух снимках, два луча и точка в пространстве. Так начинается COLMAP.', 'A detail in two photographs, two rays, and a point in space. The starting point for COLMAP.'],
  ['Сцена по фотографиям', 'A scene from photographs',
    'Снимки, начальные точки, обучение и сохранённая сцена для нового ракурса.', 'Photographs, initial points, a training run, and a saved scene to view from a new angle.'],
  ['Что выдаёт ошибку', 'Where a reconstruction goes wrong',
    'Отложенный снимок, карта ошибок и цена кадра. Где расходятся модель и фотография?', 'A held-out photograph, an error map, and the cost of a frame. Where does the model disagree with the photo?'],
  ['Кто движется в кадре?', 'What moved in the frame?',
    'Сдвиг камеры и сдвиг пятна дают похожий кадр. Что добавляет вторая камера?', 'Camera motion and object motion can look alike. What can a second camera tell us?'],
  ['У пятна появилась траектория', 'A splat gets a trajectory',
    'Центр, поворот и ширина меняются со временем. Между измерениями и за их пределами прогноз ведёт себя по-разному.', 'Center, rotation, and width change over time. A prediction between observations behaves differently beyond the last one.'],
  ['Соседи между кадрами', 'Neighbors across frames',
    'Одни и те же пятна поворачиваются вместе. Связь с соседом помогает восстановить пропущенное движение.', 'The same splats turn together. A visible neighbor helps recover motion hidden between frames.'],
  ['Как гнётся исходная сцена', 'How a canonical scene bends',
    'Сетка хранит несколько значений. Между её узлами получается непрерывное смещение.', 'A grid stores a handful of values. Interpolation turns them into a continuous displacement.'],
  ['Движущаяся сцена своими силами', 'Fitting a moving scene',
    'Два ракурса дают наблюдения для обучения. Другой ракурс и промежуточный момент остаются для проверки.', 'Two views supply the observations. Another camera and an intermediate time put the fit to the test.'],
  ['От пятна до байта', 'From a splat to a byte',
    'Центр, форма, цвет и непрозрачность занимают место. Файл и рабочая память дают разные числа.', 'Center, shape, color, and opacity all take space. File size and working memory give different totals.'],
  ['Что можно убрать из скульптуры', 'What the sculpture can lose',
    'Тот же ракурс после удаления пятен и округления чисел. Сколько байтов стоит потерянная деталь?', 'The same view after pruning and rounding. How many bytes did the missing detail save?'],
  ['Как записать движение', 'Storing motion',
    'Один и тот же путь хранится целыми кадрами или изменениями между ними. Ошибку видно на траектории.', 'A path can be stored as complete frames or changes between them. The trajectory shows where the errors accumulate.'],
  ['Выбор под ограничение', 'Choosing within a budget',
    'У сцены есть лимит в байтах. Варианты проходят один опыт, а выбранный проверяется на отложенном снимке.', 'A scene has a byte budget. The candidates go through the same trial, followed by a held-out view of the chosen model.'],
];

for (const [ru, en, ruDescription, enDescription] of sceneLessons) {
  names.ru.push(ru);
  names.en.push(en);
  descriptions.ru.push(ruDescription);
  descriptions.en.push(enDescription);
}
export const lessonNumbers = blocks.flatMap(block => block.lessons);
const introduction = [
  ['prep-01','Числа становятся измерениями','Numbers become measurements','Доли, единицы, степени и корни на размерах одного кадра.','Fractions, units, powers and roots through the dimensions of one frame.'],
  ['prep-02','Небольшая программа','A small program','Переменная, список, условие, цикл и функция на измерениях света.','Variables, lists, conditions, loops and functions using light measurements.'],
  ['prep-03','Картинка как массив','An image as an array','Строки, столбцы, каналы и файл, который открывается снова.','Rows, columns, channels and a file that opens again.'],
  ['camera-01','Свет становится пикселем','Light becomes a pixel','Объектив, сенсор, разрешение и детали между отсчётами.','Lens, sensor, resolution and detail between samples.'],
  ['camera-02','Что попадает в кадр','What fits in the frame','Фокусное расстояние, размер сенсора, кроп и положение камеры.','Focal length, sensor size, crop and camera position.'],
  ['camera-03','Где появляется резкость','Where the image is sharp','Фокусировка, диафрагма и круг нерезкости на числах.','Focus, aperture and the circle of confusion, worked through with numbers.'],
  ['camera-04','Сколько длится снимок','How long an image takes','Выдержка, смаз, частота кадров и построчное считывание.','Exposure time, motion blur, frame rate and rolling readout.'],
  ['camera-05','Свет, усиление и шум','Light, gain and noise','Одинаковая яркость скрывает разное число собранных электронов.','The same brightness can hide different numbers of collected electrons.'],
  ['camera-06','Цвет проходит через числа','Color passes through numbers','Баланс белого, линейный свет, sRGB и потерянные светлые детали.','White balance, linear light, sRGB and lost highlights.'],
  ['camera-07','Съёмка с объяснимым результатом','A capture that can be explained','Контрольная серия, разбор дефектов и сохранённые условия съёмки.','A controlled series, explained defects and a saved capture record.'],
];
export const introBlocks = [
  {number:'P',lessons:introduction.slice(0,3).map(row=>row[0]),title:{ru:'Числа, код и изображение',en:'Numbers, code and images'},short:{ru:'Подготовка',en:'Preparation'},description:{ru:'Несколько чисел постепенно превращаются в работающий опыт. Арифметика и Python разбираются рядом с задачей.',en:'A few numbers gradually become a working experiment. Arithmetic and Python appear alongside the task.'}},
  {number:'C',lessons:introduction.slice(3).map(row=>row[0]),title:{ru:'Как камера получает изображение',en:'How a camera captures an image'},short:{ru:'Камера и снимок',en:'Camera and image'},description:{ru:'Одна сцена меняется от настройки объектива, времени и света. Модели объясняют механизм, реальные фотографии показывают его след.',en:'Lens settings, time and light change one scene. Models explain the mechanism; real photographs show its effects.'}},
];
const cameraGeometry = [
  ['geometry-01','Точка и её координаты','A point and its coordinates','Положение, смещение и длина вектора на одной сцене.','Position, displacement and vector length in one scene.'],
  ['geometry-02','Оси собираются в матрицу','Axes become a matrix','Базис, умножение и обратное преобразование с числами.','Basis, multiplication and inverse transformations with numbers.'],
  ['geometry-03','Камера поворачивается','The camera rotates','Синус, косинус, положение камеры и порядок преобразований.','Sine, cosine, camera position and the order of transformations.'],
  ['geometry-04','Координаты становятся пикселями','Coordinates become pixels','Перспектива, внутренние параметры, кроп и изменение размера.','Perspective, intrinsics, cropping and resizing.'],
  ['geometry-05','Из пикселя выходит луч','A pixel defines a ray','Два известных ракурса, глубина и цена ошибки в один пиксель.','Two known views, depth and the cost of a one-pixel error.'],
  ['geometry-06','Прямая линия изгибается','A straight line bends','Радиальная и тангенциальная дисторсия, обратное отображение.','Radial and tangential distortion, and inverse mapping.'],
  ['estimation-01','Предсказание расходится со снимком','Prediction differs from the image','Остатки, единицы ошибки и влияние одного плохого измерения.','Residuals, error units and the effect of one poor measurement.'],
  ['estimation-02','Ошибка подсказывает движение','The error suggests a move','Производная, градиент и размер шага при подборе камеры.','Derivatives, gradients and step size when fitting a camera.'],
  ['estimation-03','Производная проходит через камеру','A derivative passes through the camera','Цепочка операций, Якобиан и независимая проверка расчёта.','The operation chain, Jacobian and an independent numerical check.'],
  ['estimation-04','Несколько неизвестных сразу','Several unknowns at once','Наименьшие квадраты, SVD и принятый или отклонённый шаг LM.','Least squares, SVD and an accepted or rejected LM step.'],
  ['calibration-01','Неизвестное фокусное расстояние','An unknown focal length','Измеренные точки восстанавливают четыре внутренних параметра.','Measured points recover four intrinsic parameters.'],
  ['calibration-02','Где находилась камера','Where the camera was','Известные точки предмета определяют поворот и перенос.','Known object points determine rotation and translation.'],
  ['calibration-03','Калибровка по нескольким снимкам','Calibration from several images','От гомографии до совместного уточнения и проверки на новых кадрах.','From a homography to joint refinement and testing on new images.'],
  ['sfm-01','Одна деталь на двух фотографиях','One feature in two photographs','Окрестность пикселя, описание, похожий узор и ложная пара.','Pixel patches, descriptors, repeated texture and false matches.'],
  ['sfm-02','Совпадения проходят проверку геометрией','Matches face a geometry test','Эпиполярная линия, матрица F и гипотезы RANSAC на числах.','Epipolar lines, the F matrix and RANSAC hypotheses with numbers.'],
  ['sfm-03','Две фотографии находят камеры','Two photographs locate cameras','Четыре решения, положительная глубина и неизвестный масштаб.','Four solutions, positive depth and an unknown scale.'],
  ['sfm-04','Наблюдения собираются в треки','Observations become tracks','Одна деталь в нескольких кадрах, триангуляция и независимый вид.','One feature across frames, triangulation and an independent view.'],
  ['sfm-05','Камеры и облако уточняются вместе','Cameras and a cloud refine together','Bundle adjustment, закреплённый масштаб и влияние выброса.','Bundle adjustment, fixed scale and the effect of an outlier.'],
  ['sfm-06','Фотографии проходят через COLMAP','Photographs go through COLMAP','Настоящая серия, восстановление с нуля и проверка каждого промежуточного результата.','A real image series, reconstruction from scratch and checks of each intermediate result.'],
];
const geometrySections = [
  {number:'G',lessons:cameraGeometry.slice(0,6).map(row=>row[0]),title:{ru:'Геометрия камеры',en:'Camera geometry'},short:{ru:'Геометрия',en:'Geometry'},description:{ru:'Одна точка проходит от координат в комнате до пикселя. Матрицы появляются вместе с тем действием, которое выполняют.',en:'A point travels from room coordinates to a pixel. Each matrix appears alongside the operation it performs.'}},
  {number:'M',lessons:cameraGeometry.slice(6,10).map(row=>row[0]),title:{ru:'Как находятся неизвестные числа',en:'How unknown numbers are found'},short:{ru:'Ошибка и подбор',en:'Error and estimation'},description:{ru:'Прогноз камеры расходится с измерением. Из этого расхождения постепенно складывается способ подобрать параметры.',en:'The camera prediction misses a measurement. That mismatch gradually becomes a way to fit the parameters.'}},
  {number:'R',lessons:cameraGeometry.slice(10).map(row=>row[0]),title:{ru:'От измерений к камерам и облаку',en:'From measurements to cameras and a cloud'},short:{ru:'Калибровка и SfM',en:'Calibration and SfM'},description:{ru:'Известная мишень помогает найти параметры объектива. Затем фотографии без готовых поз дают камеры, треки и облако точек.',en:'A known target helps estimate the lens parameters. Then photographs without supplied poses yield cameras, tracks and a point cloud.'}},
];
const rendering = [
  ['render-01','Мягкое пятно из нескольких действий','A soft spot from a few operations','Расстояние, ширина, квадрат, экспонента и обратный путь через логарифм.','Distance, width, a square, an exponential and the inverse path through a logarithm.'],
  ['render-02','Форма пятна в четырёх числах','A footprint in four numbers','Разброс, ковариация, поворот и вес произвольного пикселя.','Spread, covariance, rotation and the weight at an arbitrary pixel.'],
  ['render-03','Цвет проходит через слои','Color passes through layers','Линейный свет, прозрачность, порядок и оставшаяся доля фона.','Linear light, opacity, order and the remaining background contribution.'],
  ['render-04','Пятно получает объём','A splat gains volume','Три оси, срезы, собственные направления и поворот кватернионом.','Three axes, slices, principal directions and quaternion rotation.'],
  ['render-05','Объём оставляет след на экране','A volume leaves a screen footprint','Якобиан переносит форму через камеру; перспектива показывает предел приближения.','A Jacobian carries shape through the camera; perspective exposes the approximation limits.'],
  ['render-06','Из сцены получается пиксель','A scene becomes a pixel','Один расчёт соединяет форму, проекцию, порядок и цвет; файл сохраняет всю сцену.','One calculation joins shape, projection, order and color; one file preserves the scene.'],
  ['render-07','Цвет зависит от направления','Color depends on direction','Базисные функции, интеграл, 16 сферических гармоник и проверка нового ракурса.','Basis functions, an integral, 16 spherical harmonics and an unseen-view test.'],
  ['render-08','У пикселя есть площадь','A pixel has an area','Мелкое пятно, движение между отсчётами и фильтр с сохранением массы.','A tiny splat, motion between samples and a mass-preserving filter.'],
];
const renderSections=[{number:'S',lessons:rendering.map(row=>row[0]),title:{ru:'Гауссианы и построение изображения',en:'Gaussians and image formation'},short:{ru:'Гауссианы и рендер',en:'Gaussians and rendering'},description:{ru:'От колокола до одного пикселя: объёмная форма, камера, прозрачность, направленный цвет и площадь пикселя складываются в работающий рендерер.',en:'From a bell to one pixel: volumetric shape, a camera, transparency, directional color and pixel area come together in a working renderer.'}}];
const learning = [
  ['learning-01','Картинка подбирает пятна','An image fits its splats','Ошибка изображения меняет центры, размеры, цвета и прозрачность плоской сцены.','Image error changes centers, sizes, colors and opacity in a flat scene.'],
  ['learning-02','Несколько снимков меняют одну сцену','Several photographs change one scene','Параметры 3D, допустимые значения и проверка каждого градиента.','3D parameters, valid values and a check of every gradient.'],
  ['learning-03','Adam помнит прошлые шаги','Adam remembers earlier steps','Два средних, поправка смещения, разные скорости и продолжение обучения.','Two averages, bias correction, different rates and resumed training.'],
  ['learning-04','Ошибка и цвет зависят от опыта','The experiment shapes loss and color','L1, MSE, SSIM и направленный цвет сравниваются на общих фотографиях.','L1, MSE, SSIM and directional color are compared on the same photographs.'],
  ['learning-05','Состав сцены меняется','The scene changes its membership','Экранный градиент, клонирование, разделение, удаление и состояние оптимизатора.','Screen-space gradients, cloning, splitting, pruning and optimizer state.'],
  ['learning-06','Рендер считает меньше','The renderer does less work','Плитки и приближения проверяются по картинке, производным, памяти и времени.','Tiles and approximations are checked through images, gradients, memory and time.'],
  ['learning-07','Один полный цикл обучения','One complete training loop','Фотографии проходят общий тренер; каждое добавление оставляет измеримый след.','Photographs pass through one trainer; every added mechanism leaves a measurable result.'],
];
const learningSections=[{number:'L',lessons:learning.map(row=>row[0]),title:{ru:'Обучение статической сцены',en:'Learning a static scene'},short:{ru:'Обучение сцены',en:'Scene learning'},description:{ru:'От одного шага по ошибке до общего тренера: параметры, Adam, направленный цвет и изменение числа пятен проверяются на одной фотосерии.',en:'From one error-driven step to a complete trainer: parameters, Adam, directional color and changing splat counts are tested on one photographic capture.'}}];
export const allBlocks = [...introBlocks,...geometrySections,...renderSections,...learningSections,...blocks];
export const orderedLessons = allBlocks.flatMap(block=>block.lessons);
export const blockForLesson = number => allBlocks.find(block => block.lessons.includes(number));
export function lessonInfo(number, lang) {
  const item=[...introduction,...cameraGeometry,...rendering,...learning].find(row=>row[0]===number);
  return item ? {title:item[lang==='ru'?1:2],description:item[lang==='ru'?3:4]} : {title:names[lang][number-1],description:descriptions[lang][number-1]};
}
export const pad = number => typeof number==='number' ? String(number).padStart(2,'0') : String(number).startsWith('sfm-') ? 'R'+String(Number(number.slice(4))+3).padStart(2,'0') : String(number).replace('camera-','C').replace('prep-','P').replace('geometry-','G').replace('estimation-','M').replace('calibration-','R').replace('render-','S').replace('learning-','L');
export function parseRoute(hash) {
  const match = hash.match(/^#\/(ru|en)(?:\/((?:prep-|camera-|geometry-|estimation-|calibration-|sfm-|render-|learning-)?\d+))?(?:\?.*)?$/);
  const number=match?.[2]?.includes('-') ? match[2] : Number(match?.[2]);
  return {language: match?.[1], number: orderedLessons.includes(number) ? number : 0};
}
