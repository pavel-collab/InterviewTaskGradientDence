import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec
import warnings

warnings.filterwarnings('ignore')

from model import GradientDescent

class Visualizer:
    def __init__(self, solver: GradientDescent):
        self.solver = solver
        if len(self.solver.center_point_history) == 0:
            self.solver.solve()
            
        self.point_a = (self.solver.pointA.x, self.solver.pointA.y)
        self.point_b = (self.solver.pointB.x, self.solver.pointB.y)
        
        self.points_history = self.solver.center_point_history
        self.loss_history = self.solver.loss_history
    
    def create_animation(self, save_path=None, interval=100):
        """Создать анимацию визуализации"""
        # Создание фигуры с двумя подграфиками
        fig = plt.figure(figsize=(14, 6))
        gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1])
        
        # Левый график: точки на плоскости
        ax1 = plt.subplot(gs[0])
        ax1.set_xlim(min(self.point_a[0], self.point_b[0]) - 2, 
                     max(self.point_a[0], self.point_b[0]) + 2)
        ax1.set_ylim(min(self.point_a[1], self.point_b[1]) - 2,
                     max(self.point_a[1], self.point_b[1]) + 2)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_title('Точки и траектория градиентного спуска')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal', adjustable='box')
        
        # Правый график: функция потерь
        ax2 = plt.subplot(gs[1])
        ax2.set_xlim(0, len(self.loss_history))
        if len(self.loss_history) > 0:
            ax2.set_ylim(0, max(self.loss_history) * 1.1)
        ax2.set_xlabel('Итерация')
        ax2.set_ylabel('Функция потерь')
        ax2.set_title('Динамика функции потерь')
        ax2.grid(True, alpha=0.3)
        
        # Инициализация элементов для анимации
        # Левый график
        point_a_scatter = ax1.scatter([self.point_a[0]], [self.point_a[1]], 
                                      color='red', s=100, label='Точка A', zorder=5)
        point_b_scatter = ax1.scatter([self.point_b[0]], [self.point_b[1]], 
                                      color='blue', s=100, label='Точка B', zorder=5)
        
        # Инициализируем текущую точку с начальными координатами
        current_point_scatter = ax1.scatter([self.points_history[0][0]], [self.points_history[0][1]], 
                                           color='green', s=80, label='Текущая точка', zorder=5)
        
        trajectory_line, = ax1.plot([], [], 'g--', alpha=0.6, linewidth=1, 
                                   label='Траектория')
        
        # Истинная середина
        true_midpoint = ((self.point_a[0] + self.point_b[0]) / 2, (self.point_a[1] + self.point_b[1]) / 2)
        true_midpoint_scatter = ax1.scatter([true_midpoint[0]], [true_midpoint[1]], 
                                           color='orange', s=80, marker='x', 
                                           linewidths=3, label='Истинная середина', zorder=4)
        
        # Правый график
        loss_line, = ax2.plot([], [], 'r-', linewidth=2, label='Функция потерь')
        current_loss_scatter = ax2.scatter([0], [0], color='red', s=50, zorder=5)
        
        # Текст с информацией
        info_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes,
                            verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        loss_text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes,
                            verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        ax1.legend(loc='upper right')
        ax2.legend(loc='upper right')
        
        plt.tight_layout()
        
        # Функция инициализации анимации
        def init():
            # Инициализируем с начальными значениями
            current_point_scatter.set_offsets([[self.points_history[0][0], self.points_history[0][1]]])
            trajectory_line.set_data([], [])
            loss_line.set_data([], [])
            if len(self.loss_history) > 0:
                current_loss_scatter.set_offsets([[0, self.loss_history[0]]])
            info_text.set_text('')
            loss_text.set_text('')
            return [current_point_scatter, trajectory_line, loss_line, 
                   current_loss_scatter, info_text, loss_text]
        
        # Функция обновления анимации для каждого кадра
        def update(frame):
            # Обновление левого графика
            current_point = self.points_history[frame]
            
            # Обновление траектории
            traj_x = [p[0] for p in self.points_history[:frame+1]]
            traj_y = [p[1] for p in self.points_history[:frame+1]]
            trajectory_line.set_data(traj_x, traj_y)
            
            # Обновление текущей точки
            current_point_scatter.set_offsets([[current_point[0], current_point[1]]])
            
            # Обновление правого графика
            loss_x = list(range(frame+1))
            loss_y = self.loss_history[:frame+1]
            loss_line.set_data(loss_x, loss_y)
            
            # Обновление текущего значения функции потерь
            current_loss_scatter.set_offsets([[frame, self.loss_history[frame]]])
            
            # Обновление текста с информацией
            info_text.set_text(f'Итерация: {frame}\n'
                             f'Текущая точка: ({current_point[0]:.3f}, {current_point[1]:.3f})\n'
                             f'Истинная середина: ({true_midpoint[0]:.3f}, {true_midpoint[1]:.3f})')
            
            loss_text.set_text(f'Текущие потери: {self.loss_history[frame]:.6f}\n'
                             f'Минимальные потери: {min(self.loss_history[:frame+1]):.6f}')
            
            # Автоматическое масштабирование правого графика
            if frame > 0:
                ax2.set_xlim(0, max(frame + 1, len(self.loss_history)//10))
                if len(self.loss_history[:frame+1]) > 0:
                    ax2.set_ylim(0, max(self.loss_history[:frame+1]) * 1.1)
            
            return [current_point_scatter, trajectory_line, loss_line,
                   current_loss_scatter, info_text, loss_text]
        
        # Создание анимации
        anim = FuncAnimation(fig, update, frames=len(self.points_history),
                            init_func=init, interval=interval, blit=True, repeat=False)
        
        # Сохранение анимации, если указан путь
        if save_path:
            try:
                anim.save(save_path, writer='pillow', fps=1000//interval)
                print(f"Анимация сохранена как {save_path}")
            except Exception as e:
                print(f"Ошибка при сохранении анимации: {e}")
        
        plt.show()
        return anim