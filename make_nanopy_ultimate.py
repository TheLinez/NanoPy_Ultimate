import random
import math

# ==============================================================================
# 1. ВСЕ ВСТРОЕННЫЕ ФУНКЦИИ PYTHON (69 штук)
# ==============================================================================
BUILTINS = [
    {"p": ["abs", "модуль числа"], "c": "def get_abs(x): return abs(x)", "e": "abs() возвращает абсолютное значение."},
    {"p": ["all", "все истина"], "c": "def check_all(lst): return all(lst)", "e": "all() возвращает True, если все элементы истинны."},
    {"p": ["any", "хоть один истина"], "c": "def check_any(lst): return any(lst)", "e": "any() возвращает True, если хотя бы один элемент истинен."},
    {"p": ["ascii", "ascii представление"], "c": "def get_ascii(s): return ascii(s)", "e": "ascii() возвращает строку с экранированием не-ASCII символов."},
    {"p": ["bin", "двоичное число"], "c": "def to_bin(n): return bin(n)", "e": "bin() возвращает двоичное представление числа."},
    {"p": ["bool", "логическое значение"], "c": "def to_bool(x): return bool(x)", "e": "bool() преобразует значение в True или False."},
    {"p": ["bytearray", "массив байтов"], "c": "def create_ba(size): return bytearray(size)", "e": "bytearray() создаёт изменяемый массив байтов."},
    {"p": ["bytes", "объект байтов"], "c": "def create_bytes(data): return bytes(data, 'utf-8')", "e": "bytes() создаёт неизменяемый объект байтов."},
    {"p": ["callable", "проверить вызываемость"], "c": "def is_callable(obj): return callable(obj)", "e": "callable() проверяет, можно ли вызвать объект."},
    {"p": ["chr", "символ из кода"], "c": "def get_char(code): return chr(code)", "e": "chr() возвращает символ по его Unicode коду."},
    {"p": ["compile", "скомпилировать код"], "c": "def compile_code(src): return compile(src, '<string>', 'exec')", "e": "compile() компилирует строку в объект кода."},
    {"p": ["complex", "комплексное число"], "c": "def create_complex(r, i): return complex(r, i)", "e": "complex() создаёт комплексное число."},
    {"p": ["delattr", "удалить атрибут"], "c": "def delete_attr(obj, name): delattr(obj, name)", "e": "delattr() удаляет атрибут объекта."},
    {"p": ["dict", "создать словарь"], "c": "def create_dict(**kwargs): return dict(**kwargs)", "e": "dict() создаёт новый словарь."},
    {"p": ["dir", "атрибуты объекта"], "c": "def get_dir(obj): return dir(obj)", "e": "dir() возвращает список атрибутов и методов."},
    {"p": ["divmod", "деление с остатком"], "c": "def get_divmod(a, b): return divmod(a, b)", "e": "divmod() возвращает кортеж (частное, остаток)."},
    {"p": ["enumerate", "пронумеровать"], "c": "def enum_list(lst): return list(enumerate(lst))", "e": "enumerate() добавляет индексы к элементам."},
    {"p": ["eval", "вычислить выражение"], "c": "def eval_expr(expr): return eval(expr)", "e": "eval() вычисляет строку как Python-выражение."},
    {"p": ["exec", "выполнить код"], "c": "def exec_code(code): exec(code)", "e": "exec() выполняет строку как Python-код."},
    {"p": ["filter", "отфильтровать"], "c": "def filter_list(func, lst): return list(filter(func, lst))", "e": "filter() оставляет элементы, для которых func истинна."},
    {"p": ["float", "число с плавающей точкой"], "c": "def to_float(x): return float(x)", "e": "float() преобразует значение в число с плавающей точкой."},
    {"p": ["format", "форматировать"], "c": "def format_str(val): return format(val, '.2f')", "e": "format() форматирует значение по спецификатору."},
    {"p": ["frozenset", "неизменяемое множество"], "c": "def create_fs(lst): return frozenset(lst)", "e": "frozenset() создаёт неизменяемое множество."},
    {"p": ["getattr", "получить атрибут"], "c": "def get_attr(obj, name, def_val=None): return getattr(obj, name, def_val)", "e": "getattr() возвращает значение атрибута."},
    {"p": ["globals", "глобальные переменные"], "c": "def get_globals(): return globals()", "e": "globals() возвращает словарь глобальных символов."},
    {"p": ["hasattr", "проверить атрибут"], "c": "def has_attr(obj, name): return hasattr(obj, name)", "e": "hasattr() проверяет наличие атрибута."},
    {"p": ["hash", "хеш значения"], "c": "def get_hash(obj): return hash(obj)", "e": "hash() возвращает хеш-значение объекта."},
    {"p": ["hex", "шестнадцатеричное"], "c": "def to_hex(n): return hex(n)", "e": "hex() возвращает шестнадцатеричное представление."},
    {"p": ["id", "идентификатор объекта"], "c": "def get_id(obj): return id(obj)", "e": "id() возвращает уникальный идентификатор объекта."},
    {"p": ["input", "ввод от пользователя"], "c": "def get_input(prompt='> '): return input(prompt)", "e": "input() читает строку от пользователя."},
    {"p": ["int", "целое число"], "c": "def to_int(x): return int(x)", "e": "int() преобразует значение в целое число."},
    {"p": ["isinstance", "проверить тип"], "c": "def is_inst(obj, cls): return isinstance(obj, cls)", "e": "isinstance() проверяет принадлежность к классу."},
    {"p": ["issubclass", "проверить подкласс"], "c": "def is_sub(cls, parent): return issubclass(cls, parent)", "e": "issubclass() проверяет, является ли класс подклассом."},
    {"p": ["iter", "создать итератор"], "c": "def get_iter(obj): return iter(obj)", "e": "iter() возвращает итератор объекта."},
    {"p": ["len", "длина объекта"], "c": "def get_len(obj): return len(obj)", "e": "len() возвращает количество элементов."},
    {"p": ["list", "создать список"], "c": "def to_list(obj): return list(obj)", "e": "list() создаёт список из итерируемого объекта."},
    {"p": ["locals", "локальные переменные"], "c": "def get_locals(): return locals()", "e": "locals() возвращает словарь локальных символов."},
    {"p": ["map", "применить функцию"], "c": "def map_list(func, lst): return list(map(func, lst))", "e": "map() применяет функцию к каждому элементу."},
    {"p": ["max", "максимальное значение"], "c": "def get_max(lst): return max(lst)", "e": "max() возвращает максимальный элемент."},
    {"p": ["memoryview", "представление памяти"], "c": "def get_mv(obj): return memoryview(obj)", "e": "memoryview() создаёт представление памяти."},
    {"p": ["min", "минимальное значение"], "c": "def get_min(lst): return min(lst)", "e": "min() возвращает минимальный элемент."},
    {"p": ["next", "следующий элемент"], "c": "def get_next(it): return next(it)", "e": "next() возвращает следующий элемент итератора."},
    {"p": ["object", "базовый объект"], "c": "def create_obj(): return object()", "e": "object() создаёт новый базовый объект."},
    {"p": ["oct", "восьмеричное число"], "c": "def to_oct(n): return oct(n)", "e": "oct() возвращает восьмеричное представление."},
    {"p": ["open", "открыть файл"], "c": "def open_file(path, mode='r'): return open(path, mode)", "e": "open() открывает файл."},
    {"p": ["ord", "код символа"], "c": "def get_ord(char): return ord(char)", "e": "ord() возвращает Unicode код символа."},
    {"p": ["pow", "возведение в степень"], "c": "def get_pow(base, exp): return pow(base, exp)", "e": "pow() возводит число в степень."},
    {"p": ["print", "вывести на экран"], "c": "def print_msg(msg): print(msg)", "e": "print() выводит текст на экран."},
    {"p": ["range", "диапазон чисел"], "c": "def get_range(n): return list(range(n))", "e": "range() создаёт последовательность чисел."},
    {"p": ["repr", "строковое представление"], "c": "def get_repr(obj): return repr(obj)", "e": "repr() возвращает каноничное строковое представление."},
    {"p": ["reversed", "обратная последовательность"], "c": "def get_reversed(lst): return list(reversed(lst))", "e": "reversed() возвращает обратный итератор."},
    {"p": ["round", "округлить число"], "c": "def round_num(x, n=0): return round(x, n)", "e": "round() округляет число до n знаков."},
    {"p": ["setattr", "установить атрибут"], "c": "def set_attr(obj, name, val): setattr(obj, name, val)", "e": "setattr() устанавливает значение атрибута."},
    {"p": ["set", "создать множество"], "c": "def create_set(lst): return set(lst)", "e": "set() создаёт множество уникальных элементов."},
    {"p": ["slice", "срез"], "c": "def get_slice(stop): return slice(stop)", "e": "slice() создаёт объект среза."},
    {"p": ["sorted", "отсортированный список"], "c": "def get_sorted(lst): return sorted(lst)", "e": "sorted() возвращает новый отсортированный список."},
    {"p": ["str", "строковое представление"], "c": "def to_str(obj): return str(obj)", "e": "str() преобразует объект в строку."},
    {"p": ["sum", "сумма значений"], "c": "def get_sum(lst): return sum(lst)", "e": "sum() возвращает сумму элементов."},
    {"p": ["super", "родительский класс"], "c": "class Child(Parent):\n    def __init__(self): super().__init__()", "e": "super() вызывает метод родительского класса."},
    {"p": ["tuple", "создать кортеж"], "c": "def to_tuple(obj): return tuple(obj)", "e": "tuple() создаёт кортеж."},
    {"p": ["type", "тип объекта"], "c": "def get_type(obj): return type(obj)", "e": "type() возвращает тип объекта."},
    {"p": ["vars", "словарь переменных"], "c": "def get_vars(obj=None): return vars(obj)", "e": "vars() возвращает словарь атрибутов объекта."},
    {"p": ["zip", "объединить итерируемые"], "c": "def zip_lists(l1, l2): return list(zip(l1, l2))", "e": "zip() объединяет элементы нескольких итерируемых объектов."},
]

# ==============================================================================
# 2. МЕТОДЫ СТРОК, СПИСКОВ, СЛОВАРЕЙ И МНОЖЕСТВ
# ==============================================================================
COLLECTIONS = [
    # Строки
    {"p": ["capitalize", "заглавная первая буква"], "c": "def cap(s): return s.capitalize()", "e": "Делает первую букву заглавной."},
    {"p": ["casefold", "агрессивный lower"], "c": "def cf(s): return s.casefold()", "e": "Агрессивное приведение к нижнему регистру."},
    {"p": ["center", "центрировать строку"], "c": "def center_str(s, w): return s.center(w)", "e": "Центрирует строку в указанной ширине."},
    {"p": ["count", "подсчитать подстроку"], "c": "def count_sub(s, sub): return s.count(sub)", "e": "Считает количество вхождений подстроки."},
    {"p": ["encode", "кодировать строку"], "c": "def enc(s): return s.encode('utf-8')", "e": "Кодирует строку в байты."},
    {"p": ["endswith", "заканчивается на"], "c": "def ends_with(s, suf): return s.endswith(suf)", "e": "Проверяет окончание строки."},
    {"p": ["find", "найти подстроку"], "c": "def find_sub(s, sub): return s.find(sub)", "e": "Возвращает индекс первого вхождения."},
    {"p": ["index", "индекс подстроки"], "c": "def idx_sub(s, sub): return s.index(sub)", "e": "Возвращает индекс, вызывает ошибку если не найдена."},
    {"p": ["isalnum", "буквы и цифры"], "c": "def is_alnum(s): return s.isalnum()", "e": "Проверяет, состоит ли строка из букв и цифр."},
    {"p": ["isalpha", "только буквы"], "c": "def is_alpha(s): return s.isalpha()", "e": "Проверяет, состоит ли строка только из букв."},
    {"p": ["isdigit", "цифры"], "c": "def is_digit(s): return s.isdigit()", "e": "Проверяет, состоит ли строка из цифр."},
    {"p": ["islower", "нижний регистр"], "c": "def is_lower(s): return s.islower()", "e": "Проверяет, все ли буквы в нижнем регистре."},
    {"p": ["isupper", "верхний регистр"], "c": "def is_upper(s): return s.isupper()", "e": "Проверяет, все ли буквы в верхнем регистре."},
    {"p": ["join", "объединить строки"], "c": "def join_strs(sep, lst): return sep.join(lst)", "e": "Объединяет список строк с разделителем."},
    {"p": ["lower", "нижний регистр"], "c": "def to_lower(s): return s.lower()", "e": "Преобразует строку в нижний регистр."},
    {"p": ["lstrip", "удалить пробелы слева"], "c": "def lstrip_str(s): return s.lstrip()", "e": "Удаляет пробелы слева."},
    {"p": ["replace", "заменить подстроку"], "c": "def replace_sub(s, old, new): return s.replace(old, new)", "e": "Заменяет все вхождения подстроки."},
    {"p": ["split", "разбить строку"], "c": "def split_str(s, sep=None): return s.split(sep)", "e": "Разбивает строку по разделителю."},
    {"p": ["startswith", "начинается с"], "c": "def starts_with(s, pref): return s.startswith(pref)", "e": "Проверяет начало строки."},
    {"p": ["strip", "удалить пробелы"], "c": "def strip_str(s): return s.strip()", "e": "Удаляет пробелы с обоих концов."},
    {"p": ["upper", "верхний регистр"], "c": "def to_upper(s): return s.upper()", "e": "Преобразует строку в верхний регистр."},
    {"p": ["zfill", "заполнить нулями"], "c": "def zfill_str(s, w): return s.zfill(w)", "e": "Заполняет строку нулями слева до ширины w."},
    
    # Списки
    {"p": ["append", "добавить элемент"], "c": "def append_item(lst, item):\n    lst.append(item)\n    return lst", "e": "Добавляет элемент в конец списка."},
    {"p": ["clear list", "очистить список"], "c": "def clear_list(lst):\n    lst.clear()\n    return lst", "e": "Удаляет все элементы из списка."},
    {"p": ["copy list", "копировать список"], "c": "def copy_list(lst): return lst.copy()", "e": "Возвращает поверхностную копию списка."},
    {"p": ["extend", "расширить список"], "c": "def extend_list(lst, it):\n    lst.extend(it)\n    return lst", "e": "Добавляет все элементы из итерируемого объекта."},
    {"p": ["insert", "вставить по индексу"], "c": "def insert_item(lst, idx, item):\n    lst.insert(idx, item)\n    return lst", "e": "Вставляет элемент по указанному индексу."},
    {"p": ["pop", "удалить последний"], "c": "def pop_item(lst): return lst.pop()", "e": "Удаляет и возвращает последний элемент."},
    {"p": ["remove", "удалить элемент"], "c": "def remove_item(lst, item):\n    lst.remove(item)\n    return lst", "e": "Удаляет первое вхождение элемента."},
    {"p": ["reverse list", "перевернуть список"], "c": "def reverse_list(lst):\n    lst.reverse()\n    return lst", "e": "Переворачивает список на месте."},
    {"p": ["sort list", "отсортировать список"], "c": "def sort_list(lst):\n    lst.sort()\n    return lst", "e": "Сортирует список на месте."},

    # Словари
    {"p": ["clear dict", "очистить словарь"], "c": "def clear_dict(d):\n    d.clear()\n    return d", "e": "Удаляет все элементы из словаря."},
    {"p": ["get value", "получить значение"], "c": "def get_val(d, k, def_v=None): return d.get(k, def_v)", "e": "Возвращает значение по ключу или default."},
    {"p": ["items", "пары ключ-значение"], "c": "def get_items(d): return list(d.items())", "e": "Возвращает пары ключ-значение."},
    {"p": ["keys", "ключи словаря"], "c": "def get_keys(d): return list(d.keys())", "e": "Возвращает все ключи словаря."},
    {"p": ["pop dict", "удалить и вернуть"], "c": "def pop_dict(d, k): return d.pop(k)", "e": "Удаляет и возвращает значение по ключу."},
    {"p": ["update", "обновить словарь"], "c": "def update_dict(d, other):\n    d.update(other)\n    return d", "e": "Обновляет словарь из другого словаря."},
    {"p": ["values", "значения словаря"], "c": "def get_values(d): return list(d.values())", "e": "Возвращает все значения словаря."},
]

# ==============================================================================
# 3. СТАНДАРТНАЯ БИБЛИОТЕКА (os, json, math, re, datetime, random)
# ==============================================================================
STDLIB = [
    {"p": ["os path exists", "проверить существование файла"], "c": "import os\ndef file_exists(path): return os.path.isfile(path)", "e": "os.path.isfile проверяет, является ли путь файлом."},
    {"p": ["os listdir", "список файлов в директории"], "c": "import os\ndef list_files(folder): return os.listdir(folder)", "e": "os.listdir возвращает список имен файлов в директории."},
    {"p": ["json load", "прочитать json"], "c": "import json\ndef load_json(path):\n    with open(path, 'r') as f: return json.load(f)", "e": "json.load парсит файл в Python-объект."},
    {"p": ["json dump", "сохранить json"], "c": "import json\ndef save_json(path, obj):\n    with open(path, 'w') as f: json.dump(obj, f, indent=2)", "e": "json.dump сохраняет объект в файл с отступами."},
    {"p": ["math sqrt", "квадратный корень"], "c": "import math\ndef get_sqrt(n): return math.sqrt(n)", "e": "math.sqrt возвращает квадратный корень числа."},
    {"p": ["math ceil", "округлить вверх"], "c": "import math\ndef get_ceil(n): return math.ceil(n)", "e": "math.ceil округляет число до ближайшего большего целого."},
    {"p": ["math floor", "округлить вниз"], "c": "import math\ndef get_floor(n): return math.floor(n)", "e": "math.floor округляет число до ближайшего меньшего целого."},
    {"p": ["random choice", "случайный элемент"], "c": "import random\ndef get_random_choice(lst): return random.choice(lst)", "e": "random.choice возвращает случайный элемент последовательности."},
    {"p": ["random randint", "случайное число"], "c": "import random\ndef get_randint(a, b): return random.randint(a, b)", "e": "random.randint возвращает случайное целое число в диапазоне [a, b]."},
    {"p": ["re findall", "найти все совпадения"], "c": "import re\ndef find_all(pattern, text): return re.findall(pattern, text)", "e": "re.findall возвращает все непересекающиеся совпадения."},
    {"p": ["re sub", "заменить по regex"], "c": "import re\ndef replace_re(pattern, repl, text): return re.sub(pattern, repl, text)", "e": "re.sub заменяет все совпадения шаблона на строку repl."},
    {"p": ["datetime now", "текущая дата и время"], "c": "from datetime import datetime\ndef get_now(): return datetime.now()", "e": "datetime.now() возвращает текущие локальные дату и время."},
    {"p": ["sys argv", "аргументы командной строки"], "c": "import sys\ndef get_args(): return sys.argv", "e": "sys.argv содержит список аргументов командной строки."},
]

# ==============================================================================
# 4. СБОРКА ВСЕХ ЗАДАЧ И ШАБЛОНОВ
# ==============================================================================
ALL_TASKS = BUILTINS + COLLECTIONS + STDLIB

TEMPLATES = [
    lambda p, c, e: f"<|endoftext|># Задача: {p}\n# Объяснение: {e}\n{c}\n",
    lambda p, c, e: f"<|endoftext|>Вопрос: {p}\n\nОтвет: {e}\n\nВот код решения:\n```python\n{c}\n```\n",
    lambda p, c, e: f"<|endoftext|>User: Как сделать: {p}?\nAssistant: {e}\n\n{c}\n",
]

def apply_noise(text: str, prob: float = 0.15) -> str:
    if random.random() > prob: return text
    words = text.split()
    if not words: return text
    idx = random.randint(0, len(words) - 1)
    word = words[idx]
    if len(word) < 3: return text
    noise = random.choice(['swap', 'drop'])
    if noise == 'swap' and len(word) > 2:
        i = random.randint(1, len(word) - 2)
        word = word[:i] + word[i+1] + word[i] + word[i+2:]
    elif noise == 'drop':
        i = random.randint(1, len(word) - 1)
        word = word[:i] + word[i+1:]
    words[idx] = word
    return " ".join(words)

# ==============================================================================
# 5. ГЛАВНАЯ ФУНКЦИЯ ГЕНЕРАЦИИ
# ==============================================================================
def generate_dataset(num_samples: int, output_file: str):
    random.seed(42)
    lines = []
    
    print(f"🚀 Генерация {num_samples} примеров из {len(ALL_TASKS)} уникальных задач...")
    
    for i in range(num_samples):
        task = random.choice(ALL_TASKS)
        prompt = random.choice(task["p"])
        code = task["c"]
        explanation = task["e"]
        
        noisy_prompt = apply_noise(prompt, prob=0.15)
        template = random.choice(TEMPLATES)
        lines.append(template(noisy_prompt, code, explanation))
        
        if (i + 1) % 5000 == 0:
            print(f"  ✅ Сгенерировано {i + 1} / {num_samples} примеров...")
    
    print(f"💾 Запись в {output_file}...")
    full_text = "".join(lines)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(full_text)
    
    print(f"\n🎉 Успешно! Создан файл '{output_file}'.")
    print(f"📊 Всего примеров: {len(lines)}")
    print(f"📦 Размер файла: {len(full_text) / (1024*1024):.2f} МБ")

if __name__ == "__main__":
    # Ровно 39 000 примеров, как вы просили. 
    # Если захотите больше, просто поменяйте число здесь:
    generate_dataset(39000, "nanopy_ultimate_39k.txt")