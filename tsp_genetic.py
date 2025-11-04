import numpy as np    #thư viện ma trận
import matplotlib.pyplot as plt     #Vẽ biểu đồ, đồ thị
import random
from matplotlib.animation import FuncAnimation
import matplotlib

# Sử dụng backend phù hợp cho animation
matplotlib.use('TkAgg')  # Hoặc 'Qt5Agg'

print("BÀI TOÁN NGƯỜI DU LỊCH (TSP) - GENETIC ALGORITHM")


# TẠO DỮ LIỆU THÀNH PHỐ
np.random.seed(42)
num_cities = 15
cities = np.random.rand(num_cities, 2)  # tạo mảng random 15 * 2 (0,1)
city_names = [f'TP_{i}' for i in range(num_cities)]
 
# TÍNH MA TRẬN KHOẢNG CÁCH O(n²)
dist_matrix = np.zeros((num_cities, num_cities))  
for i in range(num_cities):
    for j in range(num_cities):
        dist_matrix[i][j] = np.sqrt((cities[i][0]-cities[j][0])**2 + (cities[i][1]-cities[j][1])**2)  #√((x₂-x₁)² + (y₂-y₁)²)

# Tính khoảng cách lộ trình O(n)
def calculate_distance(route):
    total_dist = 0
    for i in range(len(route)):
        total_dist += dist_matrix[route[i-1]][route[i]]
    return total_dist

# Khởi tạo quần thể O(pop_size × n log n)
def initialize_population(pop_size):
    population = []
    for _ in range(pop_size):
        individual = list(range(num_cities))
        random.shuffle(individual)
        population.append(individual)
    return population

#lai ghép  O(n²) trong trường hợp xấu nhất
def crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[start:end+1] = parent1[start:end+1]
    pointer = 0
    for i in range(size):
        if child[i] is None:
            while parent2[pointer] in child:
                pointer += 1
            child[i] = parent2[pointer]
            pointer += 1
    return child

#đột biến O(pop_size × n²)
def mutate(individual, mutation_rate=0.1):
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual

# THAM SỐ THUẬT TOÁN
POP_SIZE = 30
GENERATIONS = 100
ELITISM_COUNT = 3

# KHỞI TẠO
population = initialize_population(POP_SIZE)
best_distance = float('inf')
best_route = None
history = []
current_generation = 0

# TẠO FIGURE CHO ANIMATION
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6)) # Tạo cửa sổ với 2 biểu đồ con
fig.suptitle('GENETIC ALGORITHM - BÀI TOÁN NGƯỜI DU LỊCH (TSP)', fontsize=14, fontweight='bold')

# Khởi tạo các line cho animation
route_line, = ax1.plot([], [], 'o-', markersize=6, linewidth=2, color='blue')
current_route_line, = ax1.plot([], [], 'o--', markersize=4, linewidth=1, color='red', alpha=0.7)
best_line, = ax2.plot([], [], 'b-', linewidth=2, label='Tốt nhất')
avg_line, = ax2.plot([], [], 'r-', linewidth=2, label='Trung bình')
current_point = ax2.scatter([], [], color='green', s=100, zorder=5)

# Cấu hình subplot 1 - Lộ trình
ax1.set_xlim(-0.1, 1.1)
ax1.set_ylim(-0.1, 1.1)
ax1.set_title('LỘ TRÌNH TỐT NHẤT')
ax1.set_xlabel('X Coordinate')
ax1.set_ylabel('Y Coordinate')
ax1.grid(True, alpha=0.3)

# Vẽ các thành phố
for i, city in enumerate(cities):
    ax1.plot(city[0], city[1], 'ro', markersize=8)
    ax1.text(city[0] + 0.02, city[1] + 0.02, str(i), fontsize=8, fontweight='bold')

# Cấu hình subplot 2 - Quá trình hội tụ
ax2.set_xlim(0, GENERATIONS)
ax2.set_ylim(2, 8)  # Điều chỉnh theo kết quả thực tế
ax2.set_title('QUÁ TRÌNH HỘI TỤ')
ax2.set_xlabel('Thế hệ')
ax2.set_ylabel('Khoảng cách')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Text hiển thị thông tin
info_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

def run_one_generation():
    """Chạy một thế hệ của genetic algorithm"""
    global population, best_distance, best_route, current_generation, history
    
    if current_generation >= GENERATIONS:
        return False
    
    # ĐÁNH GIÁ FITNESS
    fitness = []
    distances = []
    for ind in population:
        dist = calculate_distance(ind)  #tính khoảng cách lộ trình
        distances.append(dist)
        fitness.append(1/dist) #khoảng cách ngắn
    
    # TÌM CÁ THỂ TỐT NHẤT
    current_best_idx = np.argmax(fitness)  # Chỉ số cá thể tốt nhất
    current_best_dist = distances[current_best_idx]
    current_best_route = population[current_best_idx]
    
    # CẬP NHẬT BEST EVER
    if current_best_dist < best_distance:
        best_distance = current_best_dist
        best_route = current_best_route.copy()
    
    # LƯU LỊCH SỬ
    history.append({
        'generation': current_generation,
        'best_distance': best_distance,
        'current_best': current_best_dist,
        'avg_distance': np.mean(distances),
        'current_route': current_best_route
    })
    
    # CHỌN LỌC VÀ TẠO THẾ HỆ MỚI
    new_population = []
    
    # ELITISM
    sorted_indices = np.argsort(fitness)[::-1]
    for i in range(ELITISM_COUNT):
        new_population.append(population[sorted_indices[i]])
    
    # TẠO CÁ THỂ MỚI
    while len(new_population) < POP_SIZE:
        # Tournament selection
        tournament1 = random.sample(range(POP_SIZE), 3)
        winner1_idx = max(tournament1, key=lambda x: fitness[x])
        parent1 = population[winner1_idx]
        
        tournament2 = random.sample(range(POP_SIZE), 3)
        winner2_idx = max(tournament2, key=lambda x: fitness[x])
        parent2 = population[winner2_idx]
        
        # Crossover và mutation tạo quần thể
        child = crossover(parent1, parent2)
        child = mutate(child, mutation_rate=0.1) #đột biến
        new_population.append(child)
    
    population = new_population
    current_generation += 1
    
    return True

def update(frame):
    """Hàm update cho animation"""
    if not run_one_generation():
        return route_line, current_route_line, best_line, avg_line, current_point, info_text
    
    current_data = history[-1]
    
    # CẬP NHẬT SUBPLOT 1 - LỘ TRÌNH
    # Lộ trình tốt nhất mọi thời đại
    best_x = [cities[i][0] for i in best_route] + [cities[best_route[0]][0]]
    best_y = [cities[i][1] for i in best_route] + [cities[best_route[0]][1]]
    route_line.set_data(best_x, best_y)
    
    # Lộ trình tốt nhất hiện tại
    current_x = [cities[i][0] for i in current_data['current_route']] + [cities[current_data['current_route'][0]][0]]
    current_y = [cities[i][1] for i in current_data['current_route']] + [cities[current_data['current_route'][0]][1]]
    current_route_line.set_data(current_x, current_y)
    
    # CẬP NHẬT SUBPLOT 2 - QUÁ TRÌNH HỘI TỤ
    generations = [h['generation'] for h in history]
    best_distances = [h['best_distance'] for h in history]
    avg_distances = [h['avg_distance'] for h in history]
    
    best_line.set_data(generations, best_distances)
    avg_line.set_data(generations, avg_distances)
    
    # Điểm hiện tại
    current_point.set_offsets([[current_generation, current_data['current_best']]])
    
    # Điều chỉnh trục y nếu cần
    if len(best_distances) > 0:
        current_min = min(best_distances)
        current_max = max(avg_distances[:current_generation+1])
        ax2.set_ylim(current_min * 0.9, current_max * 1.1)
    
    # CẬP NHẬT THÔNG TIN
    info_text.set_text(
        f'Thế hệ: {current_generation}/{GENERATIONS}\n'
        f'Tốt nhất: {best_distance:.4f}\n'
        f'Hiện tại: {current_data["current_best"]:.4f}\n'
        f'Trung bình: {current_data["avg_distance"]:.4f}\n'
        f'Cải thiện: {history[0]["best_distance"] - best_distance:.4f}'
    )
    
    # CẬP NHẬT TIÊU ĐỀ
    ax1.set_title(f'LỘ TRÌNH TỐT NHẤT - Thế hệ {current_generation}')
    ax2.set_title(f'QUÁ TRÌNH HỘI TỤ - Thế hệ {current_generation}')
    
    return route_line, current_route_line, best_line, avg_line, current_point, info_text

# TẠO ANIMATION
print(" ĐANG KHỞI CHẠY ANIMATION...")
print(" MỞ CỬA SỐ BIỂU ĐỒ ĐỂ XEM QUÁ TRÌNH TIẾN HÓA")

animation = FuncAnimation(
    fig, update, frames=GENERATIONS, 
    interval=300, blit=False, repeat=False
)

plt.tight_layout()
plt.show()

# IN KẾT QUẢ CUỐI CÙNG KHI ĐÓNG CỬA SỐ
print(f"\n KẾT THÚC!")
print(f"Kết quả tốt nhất: {best_distance:.4f}")
print("")

print(f" Số thế hệ đã chạy: {current_generation}")