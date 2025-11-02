import numpy as np
import matplotlib.pyplot as plt
import random
from matplotlib.animation import FuncAnimation
import matplotlib

matplotlib.use('TkAgg')

print("🏭 BÀI TOÁN LẬP LỊCH SẢN XUẤT - GENETIC ALGORITHM LIVE")
print("=" * 50)

class JobShopProblem:
    def __init__(self):
        self.jobs = [
            [(0, 3), (1, 2), (2, 2)],  
            [(0, 2), (2, 1), (1, 4)],  
            [(1, 4), (2, 3)]           
        ]
        self.num_machines = 3
        self.num_jobs = len(self.jobs)
        
    def decode_schedule(self, chromosome):
        machine_times = [0] * self.num_machines
        job_progress = [0] * self.num_jobs
        job_completion = [0] * self.num_jobs
        schedule_info = []
        
        for job_idx in chromosome:
            job = self.jobs[job_idx]
            current_op = job_progress[job_idx]
            machine, duration = job[current_op]
            
            start_time = max(machine_times[machine], job_completion[job_idx])
            end_time = start_time + duration
            
            schedule_info.append({
                'job': job_idx,
                'operation': current_op,
                'machine': machine,
                'start': start_time,
                'end': end_time,
                'duration': duration
            })
            
            machine_times[machine] = end_time
            job_completion[job_idx] = end_time
            job_progress[job_idx] += 1
        
        return max(job_completion), schedule_info

def initialize_population(pop_size, jobs):
    population = []
    job_sequence = []
    for job_idx, job in enumerate(jobs):
        job_sequence.extend([job_idx] * len(job))
    
    for _ in range(pop_size):
        individual = job_sequence.copy()
        random.shuffle(individual)
        population.append(individual)
    return population

# ✅ Job Order Crossover (JOX) chuẩn cho Job Shop
def scheduling_crossover(parent1, parent2):
    length = len(parent1)
    cut = random.randint(1, length - 2)

    child = parent1[:cut]
    
    job_counts = {job: child.count(job) for job in set(parent1)}
    target_counts = {job: parent1.count(job) for job in set(parent1)}
    
    for job in parent2:
        if job_counts[job] < target_counts[job]:
            child.append(job)
            job_counts[job] += 1

    return child

# ✅ Mutation block swap
def mutate(child):
    if random.random() < 0.2:
        i, j = sorted(random.sample(range(len(child)), 2))
        child[i:j] = reversed(child[i:j])
    return child

POP_SIZE = 25
GENERATIONS = 100
ELITISM_COUNT = 2

problem = JobShopProblem()
population = initialize_population(POP_SIZE, problem.jobs)
best_makespan = float('inf')
best_schedule = None
best_schedule_info = None
history = []
current_generation = 0

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('GENETIC ALGORITHM - BÀI TOÁN LẬP LỊCH SẢN XUẤT LIVE', fontsize=14, fontweight='bold')

ax1.set_xlim(0, 20)
ax1.set_ylim(-0.5, problem.num_machines - 0.5)
ax1.set_xticks(range(0, 25, 2))
ax1.set_title('BIỂU ĐỒ GANTT - LỊCH TRÌNH HIỆN TẠI', fontweight='bold')
ax1.set_xlabel('Thời gian (giờ)')
ax1.set_ylabel('Máy')
ax1.set_yticks(range(problem.num_machines))
ax1.set_yticklabels([f'Máy {i}' for i in range(problem.num_machines)])
ax1.grid(True, alpha=0.3)

ax2.set_xlim(0, GENERATIONS)
ax2.set_title('QUÁ TRÌNH HỘI TỤ MAKESPAN', fontweight='bold')
ax2.set_xlabel('Thế hệ')
ax2.set_ylabel('Makespan (giờ)')
ax2.grid(True, alpha=0.3)

ax3.axis('off')
ax3.set_title('THÔNG TIN CHI TIẾT', fontweight='bold')

colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

gantt_bars = []
best_line, = ax2.plot([], [], 'b-', linewidth=3, label='Makespan tốt nhất')
current_point = ax2.scatter([], [], color='red', s=80, zorder=5, label='Hiện tại')

info_text = ax3.text(0.05, 0.9, '', transform=ax3.transAxes, verticalalignment='top',
                    fontsize=11, fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

def run_one_generation():
    global population, best_makespan, best_schedule, best_schedule_info, current_generation, history
    
    if current_generation >= GENERATIONS:
        return False
    
    fitness = []
    makespans = []
    schedule_infos = []
    
    for ind in population:
        makespan, schedule_info = problem.decode_schedule(ind)
        makespans.append(makespan)
        fitness.append(1/makespan)
        schedule_infos.append(schedule_info)
    
    current_best_idx = np.argmax(fitness)
    current_best_makespan = makespans[current_best_idx]
    current_schedule = population[current_best_idx]
    current_schedule_info = schedule_infos[current_best_idx]
    
    improvement = "Không cải thiện"
    if current_best_makespan < best_makespan:
        improvement = f"🎉 Cải thiện: {best_makespan - current_best_makespan:.1f} giờ"
        best_makespan = current_best_makespan
        best_schedule = current_schedule.copy()
        best_schedule_info = current_schedule_info
    
    history.append({
        'generation': current_generation,
        'best_makespan': best_makespan,
        'current_best': current_best_makespan,
        'avg_makespan': np.mean(makespans),
        'current_schedule': current_schedule,
        'schedule_info': current_schedule_info,
        'improvement': improvement
    })
    
    sorted_idx = np.argsort(fitness)[::-1]
    new_population = [population[sorted_idx[i]] for i in range(ELITISM_COUNT)]

    while len(new_population) < POP_SIZE:
        p1, p2 = random.sample(population, 2)
        child = scheduling_crossover(p1, p2)
        child = mutate(child)
        new_population.append(child)
    
    population = new_population
    current_generation += 1
    return True

def update(frame):
    global gantt_bars
    
    if not run_one_generation():
        return
    
    data = history[-1]
    
    # ✅ XÓA TEXT CŨ TRÊN GANTT
    for txt in ax1.texts:
        txt.remove()

    for bar in gantt_bars:
        for patch in bar:
            patch.remove()
    gantt_bars.clear()

    machine_tasks = [[] for _ in range(problem.num_machines)]
    for task in data['schedule_info']:
        machine_tasks[task['machine']].append(task)
    
    for m in range(problem.num_machines):
        for t in machine_tasks[m]:
            color = colors[t['job']]
            bar = ax1.barh(m, t['duration'], left=t['start'], color=color, edgecolor='black', alpha=0.8)
            gantt_bars.append(bar)
            ax1.text((t['start'] + t['end'])/2, m, f'J{t["job"]}O{t["operation"]}', 
                     ha='center', va='center', fontsize=8)

    generations = [h['generation'] for h in history]
    best_vals = [h['best_makespan'] for h in history]

    best_line.set_data(generations, best_vals)
    current_point.set_offsets([[current_generation, data['current_best']]])

    ax2.set_xlim(0, max(10, current_generation + 2))
    ax2.set_ylim(min(best_vals) * 0.9, max(best_vals) * 1.05)

    info_text.set_text(
        f'THẾ HỆ: {current_generation}/{GENERATIONS}\n'
        f'🏆 TỐT NHẤT: {best_makespan:.1f} giờ\n'
        f'📊 HIỆN TẠI: {data["current_best"]:.1f} giờ\n'
        f'📈 TRUNG BÌNH: {data["avg_makespan"]:.1f} giờ\n'
        f'📉 GIẢM: {history[0]["best_makespan"] - best_makespan:.1f} giờ\n'
        f'🎯 LỊCH TRÌNH: {data["current_schedule"]}\n'
        f'{data["improvement"]}'
    )

    return gantt_bars + [best_line, current_point, info_text]

print("🔄 Chạy GA...")
animation = FuncAnimation(fig, update, frames=GENERATIONS, interval=800, blit=False)
plt.tight_layout()
plt.show()
