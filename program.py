"""
Лабораторная работа №5
Генерирование равномерно распределенных псевдослучайных последовательностей
Вариант 5: Конгруэнтный генератор со случайными параметрами
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
from scipy.stats import chi2
import math
from typing import List, Tuple, Optional


class RandomParamGenerator:
    """
    Класс для генерации псевдослучайных последовательностей 
    с использованием конгруэнтного метода со случайными параметрами.
    
    Attributes:
        x0 (int): Начальное значение последовательности
        N (int): Модуль (размер алфавита)
        B (List[Tuple[int, int]]): Множество параметров (a, b)
        state (int): Текущее состояние генератора
    """
    
    def __init__(self, x0: int, N: int, B: List[Tuple[int, int]]):
        """
        Инициализация генератора.
        
        Args:
            x0: Начальное значение последовательности
            N: Модуль (размер алфавита)
            B: Множество параметров (a, b) для генерации
        """
        self.x0 = x0
        self.N = N
        self.B = B
        self.state = x0
        self._validate_parameters()
    
    def _validate_parameters(self) -> None:
        """Проверка корректности параметров генератора."""
        if self.x0 < 0 or self.x0 >= self.N:
            raise ValueError(f"Начальное значение x0 должно быть в диапазоне [0, {self.N-1}]")
        
        if not self.B:
            raise ValueError("Множество параметров B не может быть пустым")
        
        for a, b in self.B:
            if a <= 0 or a >= self.N:
                raise ValueError(f"Параметр a должен быть в диапазоне (0, {self.N})")
            if b < 0 or b >= self.N:
                raise ValueError(f"Параметр b должен быть в диапазоне [0, {self.N-1}]")
    
    def next(self, a: int, b: int) -> int:
        """
        Генерация следующего элемента последовательности.
        
        Args:
            a: Параметр множителя
            b: Параметр приращения
            
        Returns:
            Следующий элемент последовательности
        """
        self.state = (a * self.state + b) % self.N
        return self.state
    
    def generate_sequence(self, length: int, case: int = 1) -> List[int]:
        """
        Генерация последовательности заданной длины.
        
        Args:
            length: Длина генерируемой последовательности
            case: Режим работы (1 - фиксированные параметры, 2 - случайные)
            
        Returns:
            Список сгенерированных элементов
        """
        if length <= 0:
            raise ValueError("Длина последовательности должна быть положительной")
        
        sequence = [self.x0]
        self.state = self.x0
        
        if case == 1:
            # Режим 1: циклический выбор параметров из множества B
            for i in range(1, length):
                a, b = self.B[i % len(self.B)]
                sequence.append(self.next(a, b))
        else:
            # Режим 2: случайный выбор параметров
            for i in range(1, length):
                a, b = self.B[np.random.randint(0, len(self.B))]
                sequence.append(self.next(a, b))
        
        return sequence


class SequenceAnalyzer:
    """
    Класс для анализа свойств псевдослучайных последовательностей.
    
    Methods:
        find_period: Поиск периода последовательности
        calculate_statistics: Вычисление статистических характеристик
    """
    
    @staticmethod
    def find_period(sequence: List[int], max_period_check: int = 10000) -> int:
        """
        Поиск периода последовательности.
        
        Args:
            sequence: Анализируемая последовательность
            max_period_check: Максимальная длина проверяемого периода
            
        Returns:
            Найденный период последовательности
        """
        n = len(sequence)
        max_period = min(max_period_check, n // 2)
        
        for period in range(1, max_period + 1):
            is_periodic = True
            # Проверяем повторяемость для нескольких блоков
            for i in range(min(5, n // period - 1)):
                start = i * period
                end = (i + 1) * period
                next_start = (i + 1) * period
                next_end = (i + 2) * period
                
                if next_end > n:
                    break
                    
                if sequence[start:end] != sequence[next_start:next_end]:
                    is_periodic = False
                    break
            
            if is_periodic:
                return period
        
        return n  # Если период не найден, возвращаем длину последовательности
    
    @staticmethod
    def calculate_statistics(sequence: List[int], N: int) -> dict:
        """
        Вычисление статистических характеристик последовательности.
        
        Args:
            sequence: Анализируемая последовательность
            N: Размер алфавита
            
        Returns:
            Словарь со статистическими характеристиками
        """
        stats = {}
        
        # Базовые статистики
        stats['length'] = len(sequence)
        stats['mean'] = np.mean(sequence)
        stats['std'] = np.std(sequence)
        stats['min'] = np.min(sequence)
        stats['max'] = np.max(sequence)
        
        # Распределение значений
        unique, counts = np.unique(sequence, return_counts=True)
        stats['unique_count'] = len(unique)
        stats['distribution'] = dict(zip(unique, counts))
        
        # Идеальное распределение для равномерного распределения
        expected_count = len(sequence) / N
        stats['expected_distribution'] = expected_count
        
        return stats


class StatisticalTester:
    """
    Класс для статистической проверки качества псевдослучайных последовательностей.
    
    Methods:
        chi_squared_test: Проверка равномерности распределения критерием χ²
        run_tests: Запуск комплекса статистических тестов
    """
    
    @staticmethod
    def chi_squared_test(sequence: List[int], N: int, alpha: float = 0.05) -> dict:
        """
        Проверка гипотезы о равномерном распределении критерием χ²-Пирсона.
        
        Args:
            sequence: Проверяемая последовательность
            N: Размер алфавита
            alpha: Уровень значимости
            
        Returns:
            Словарь с результатами теста
        """
        n = len(sequence)
        
        # Определение количества интервалов
        if N < 10:
            K = N
        else:
            K = max(5, int(5 * math.log10(n)))
        
        # Построение гистограммы
        observed, bin_edges = np.histogram(sequence, bins=K, range=(0, N))
        expected_frequency = n / K
        
        # Вычисление статистики χ²
        chi2_stat = np.sum((observed - expected_frequency) ** 2 / expected_frequency)
        
        # Критическое значение
        degrees_of_freedom = K - 1
        critical_value = chi2.ppf(1 - alpha, degrees_of_freedom)
        
        # Проверка гипотезы
        is_uniform = chi2_stat <= critical_value
        
        return {
            'chi2_statistic': chi2_stat,
            'critical_value': critical_value,
            'degrees_of_freedom': degrees_of_freedom,
            'is_uniform': is_uniform,
            'intervals_count': K,
            'observed_frequencies': observed,
            'expected_frequency': expected_frequency
        }
    
    @staticmethod
    def run_comprehensive_tests(sequence: List[int], N: int) -> dict:
        """
        Запуск комплекса статистических тестов.
        
        Args:
            sequence: Проверяемая последовательность
            N: Размер алфавита
            
        Returns:
            Словарь с результатами всех тестов
        """
        results = {}
        
        # Тест χ²
        results['chi_squared'] = StatisticalTester.chi_squared_test(sequence, N)
        
        # Дополнительные статистики
        results['basic_stats'] = {
            'length': len(sequence),
            'mean': np.mean(sequence),
            'variance': np.var(sequence),
            'min': np.min(sequence),
            'max': np.max(sequence)
        }
        
        return results


class ApplicationGUI:
    """
    Графический интерфейс для работы с конгруэнтным генератором со случайными параметрами.
    
    Attributes:
        root: Основное окно приложения
        generator: Экземпляр генератора последовательностей
        analyzer: Экземпляр анализатора последовательностей
        tester: Экземпляр статистического тестера
    """
    
    def __init__(self, root):
        """
        Инициализация графического интерфейса.
        
        Args:
            root: Основное окно Tkinter
        """
        self.root = root
        self.root.title("Конгруэнтный генератор со случайными параметрами - Вариант 5")
        self.root.geometry("800x600")
        
        # Инициализация компонентов
        self.generator = None
        self.analyzer = SequenceAnalyzer()
        self.tester = StatisticalTester()
        
        self.setup_ui()
    
    def setup_ui(self):
        """Настройка пользовательского интерфейса."""
        # Основной фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настройка весов строк и столбцов для растягивания
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Заголовок
        title_label = ttk.Label(main_frame, 
                               text="Конгруэнтный генератор со случайными параметрами",
                               font=('Arial', 14, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Параметры генератора
        params_frame = ttk.LabelFrame(main_frame, text="Параметры генератора", padding="10")
        params_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        params_frame.columnconfigure(1, weight=1)
        
        # Начальное значение
        ttk.Label(params_frame, text="Начальное значение x0:").grid(row=0, column=0, sticky=tk.W)
        self.x0_entry = ttk.Entry(params_frame)
        self.x0_entry.insert(0, "1")
        self.x0_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        
        # Длина последовательности
        ttk.Label(params_frame, text="Длина последовательности:").grid(row=1, column=0, sticky=tk.W)
        self.length_entry = ttk.Entry(params_frame)
        self.length_entry.insert(0, "1000")
        self.length_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        
        # Выбор случая
        ttk.Label(params_frame, text="Режим работы:").grid(row=2, column=0, sticky=tk.W)
        self.case_var = tk.StringVar(value="1")
        
        case_frame = ttk.Frame(params_frame)
        case_frame.grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        
        ttk.Radiobutton(case_frame, text="Случай 1: B = {(3,0),(3,1),(3,2)}", 
                       variable=self.case_var, value="1").pack(anchor=tk.W)
        ttk.Radiobutton(case_frame, text="Случай 2: B - произвольное, |B|=5", 
                       variable=self.case_var, value="2").pack(anchor=tk.W)
        
        # Кнопки управления
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=(0, 10))
        
        ttk.Button(button_frame, text="Сгенерировать и проанализировать", 
                  command=self.run_analysis).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="Очистить результаты", 
                  command=self.clear_results).pack(side=tk.LEFT)
        ttk.Button(button_frame, text="Выход", 
                  command=self.root.quit).pack(side=tk.LEFT, padx=(10, 0))
        
        # Область вывода результатов
        results_frame = ttk.LabelFrame(main_frame, text="Результаты", padding="10")
        results_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
        main_frame.rowconfigure(3, weight=1)
        
        self.results_text = scrolledtext.ScrolledText(results_frame, width=80, height=20)
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
    
    def run_analysis(self):
        """Запуск генерации и анализа последовательности."""
        try:
            # Чтение параметров
            x0 = int(self.x0_entry.get())
            length = int(self.length_entry.get())
            case = int(self.case_var.get())
            N = 15
            
            # Проверка параметров
            if x0 < 0 or x0 >= N:
                raise ValueError(f"x0 должен быть в диапазоне [0, {N-1}]")
            if length <= 0:
                raise ValueError("Длина последовательности должна быть положительной")
            
            # Настройка множества параметров B
            if case == 1:
                B = [(3, 0), (3, 1), (3, 2)]
                case_description = "Случай 1: B = {(3,0),(3,1),(3,2)}"
            else:
                # Генерация 5 случайных пар параметров
                B = []
                for _ in range(5):
                    a = np.random.randint(1, N)  # a ≠ 0
                    b = np.random.randint(0, N)
                    B.append((a, b))
                case_description = f"Случай 2: B = {B}"
            
            # Создание генератора
            self.generator = RandomParamGenerator(x0, N, B)
            
            # Генерация последовательности
            sequence = self.generator.generate_sequence(length, case)
            
            # Анализ последовательности
            period = self.analyzer.find_period(sequence)
            stats = self.analyzer.calculate_statistics(sequence, N)
            test_results = self.tester.run_comprehensive_tests(sequence, N)
            
            # Формирование отчета
            self.display_results(sequence, period, stats, test_results, case_description)
            
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", f"Некорректные параметры: {e}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Неожиданная ошибка: {e}")
    
    def display_results(self, sequence: List[int], period: int, stats: dict, 
                       test_results: dict, case_description: str):
        """
        Отображение результатов анализа.
        
        Args:
            sequence: Сгенерированная последовательность
            period: Найденный период
            stats: Статистические характеристики
            test_results: Результаты статистических тестов
            case_description: Описание выбранного случая
        """
        output = f"{'='*60}\n"
        output += "РЕЗУЛЬТАТЫ АНАЛИЗА ПОСЛЕДОВАТЕЛЬНОСТИ\n"
        output += f"{'='*60}\n\n"
        
        # Информация о параметрах
        output += f"{case_description}\n"
        output += f"Параметры: x0={self.generator.x0}, N={self.generator.N}, длина={len(sequence)}\n"
        output += f"Множество B: {self.generator.B}\n\n"
        
        # Последовательность (первые 50 элементов)
        output += f"Последовательность (первые 50 элементов):\n"
        output += f"{sequence[:50]}\n\n"
        
        # Период
        output += f"Период последовательности: {period}\n\n"
        
        # Базовые статистики
        output += "БАЗОВЫЕ СТАТИСТИКИ:\n"
        output += f"  Длина: {stats['length']}\n"
        output += f"  Среднее: {stats['mean']:.4f}\n"
        output += f"  Стандартное отклонение: {stats['std']:.4f}\n"
        output += f"  Минимум: {stats['min']}\n"
        output += f"  Максимум: {stats['max']}\n"
        output += f"  Уникальных значений: {stats['unique_count']} из {self.generator.N}\n\n"
        
        # Результаты теста χ²
        chi2_info = test_results['chi_squared']
        output += "ТЕСТ РАВНОМЕРНОСТИ (χ²-Пирсона):\n"
        output += f"  χ²-статистика: {chi2_info['chi2_statistic']:.4f}\n"
        output += f"  Критическое значение: {chi2_info['critical_value']:.4f}\n"
        output += f"  Степени свободы: {chi2_info['degrees_of_freedom']}\n"
        output += f"  Количество интервалов: {chi2_info['intervals_count']}\n"
        output += f"  Равномерность: {'ДА ✓' if chi2_info['is_uniform'] else 'НЕТ ✗'}\n\n"
        
        # Распределение значений
        output += "РАСПРЕДЕЛЕНИЕ ЗНАЧЕНИЙ:\n"
        for value, count in sorted(stats['distribution'].items()):
            expected = stats['expected_distribution']
            deviation = abs(count - expected) / expected * 100
            output += f"  {value:2d}: {count:4d} (ожидалось: {expected:5.1f}, отклонение: {deviation:5.1f}%)\n"
        
        output += f"\n{'='*60}\n"
        
        # Вывод результатов
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, output)
        
        # Сохранение в файл
        self.save_results_to_file(output)
    
    def save_results_to_file(self, content: str):
        """
        Сохранение результатов в файл.
        
        Args:
            content: Текст для сохранения
        """
        try:
            with open("generator_results.txt", "w", encoding="utf-8") as f:
                f.write(content)
            messagebox.showinfo("Успех", "Результаты сохранены в файл 'generator_results.txt'")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить результаты: {e}")
    
    def clear_results(self):
        """Очистка области результатов."""
        self.results_text.delete(1.0, tk.END)


def main():
    """Основная функция запуска приложения."""
    try:
        root = tk.Tk()
        app = ApplicationGUI(root)
        root.mainloop()
    except Exception as e:
        print(f"Критическая ошибка при запуске приложения: {e}")


if __name__ == "__main__":
    main()
