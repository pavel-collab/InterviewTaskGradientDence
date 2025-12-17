import sys
import os

from model import Point, GradientDescent
from visualizer import Visualizer

SAVE_PATH = 'images'

def main():
    if len(sys.argv) == 1:
        print("Usage: python3 main.py pointA.x pointA.y pointB.x pointB.y")
        return
    
    pointA = Point(float(sys.argv[1]), float(sys.argv[2]))
    pointB = Point(float(sys.argv[3]), float(sys.argv[4]))
    
    gradient_decent = GradientDescent(pointA=pointA, pointB=pointB)
    solve_time = gradient_decent.solve()
    
    print(f"[DEBUG] solution takes {solve_time} sec")
    
    visualizer = Visualizer(
        solver=gradient_decent
    )
    
    if not os.path.exists(SAVE_PATH):
        os.mkdir(SAVE_PATH)
    
    # Создание анимации
    anim = visualizer.create_animation(save_path=f'./{SAVE_PATH}/solution.gif')

if __name__ == '__main__':
    main()