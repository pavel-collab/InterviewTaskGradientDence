from dataclasses import dataclass
import random
import math
import time

@dataclass
class Point:
    x: float
    y: float

class GradientDescent:
    def __init__(self, pointA: Point, pointB: Point):
        self.pointA = pointA
        self.pointB = pointB
        
        self.center_point = Point(x=random.randint(-5, 5), y=random.randint(-5, 5))
        
        self.center_point_history = []
        self.loss_history = []
        
        self.lr = 1e-3
        self.eps = 1e-3
        self.max_steps = 1e4
        
    @staticmethod   
    def point_distance(point_1: Point, point_2: Point):
        return (point_1.x - point_2.x)**2 + (point_1.y - point_2.y)**2
        
    def loss(self):
        return ( \
                GradientDescent.point_distance(self.center_point, self.pointA) - \
                GradientDescent.point_distance(self.center_point, self.pointB) \
            )**2 + \
        GradientDescent.point_distance(self.center_point, self.pointA) + \
        GradientDescent.point_distance(self.center_point, self.pointB)
    
    def loss_grad(self):
        #TODO this artefacts can be imported as a property class arguments, use x_A, x_B, y_A, y_B instead
        x = self.center_point.x
        y = self.center_point.y
        x_1 = self.pointA.x
        y_1 = self.pointA.y
        x_2 = self.pointB.x
        y_2 = self.pointB.y
        
        dist = GradientDescent.point_distance(self.pointA, self.center_point) - GradientDescent.point_distance(self.pointB, self.center_point)
        
        grad_x = 4 * dist * (x_2 - x_1) + 2 * (2*x - x_1 - x_2)
        grad_y = 4 * dist * (y_2 - y_1) + 2 * (2*y - y_1 - y_2)
        return (grad_x, grad_y)
    
    def solve(self):
        step = 0
        start_time = time.time()
        
        while abs(math.sqrt(self.loss() / 2) - math.sqrt(GradientDescent.point_distance(self.pointA, self.pointB)) / 2) > self.eps:
            self.center_point_history.append((self.center_point.x, self.center_point.y))
            self.loss_history.append(self.loss())
            
            grad_x, grad_y = self.loss_grad()
            
            self.center_point.x = self.center_point.x - self.lr*grad_x
            self.center_point.y = self.center_point.y - self.lr*grad_y
            
            step += 1
            if step > self.max_steps:
                break
            
        end_time = time.time()
        return float(end_time - start_time)