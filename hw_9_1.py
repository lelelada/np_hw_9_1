import numpy as np
import matplotlib.pyplot as plt
# Використовуємо 'gym' для 'FrozenLake-v1'. Для нових версій Python може знадобитися 'pip install gymnasium'
import gym

# --- FIX: Сумісністьна заплата для numpy (усунення AttributeError: 'bool8') ---
# Цей блок допомагає вирішити конфлікти версій між старими залежностями (наприклад, gym) 
# та новими версіями numpy, де np.bool8 було видалено.
try:
    if not hasattr(np, 'bool8'):
        np.bool8 = np.bool_
except AttributeError:
    pass
# ----------------------------------------------------------------------------------


# --- 1. Допоміжна функція для візуалізації ---
def show_render(img):
    """
    Відображає зображення середовища.
    Ця функція використовує matplotlib для показу кадру з 'rgb_array'.
    """
    plt.imshow(img)
    plt.axis('off')  # Вимкнути вісі
    plt.title("Поточний стан середовища FrozenLake")
    plt.show()

# --- 2. Функція оцінки політики (Policy Evaluation) ---
def compute_value_function(policy, env, gamma=1.0, threshold=1e-10):
    """
    Обчислює функцію цінності V(s) для заданої політики (policy).
    Це реалізація кроку 'Оцінка політики' в Ітерації за політиками.

    Args:
        policy (np.ndarray): Таблиця політики, де policy[s] - дія для стану s.
        env (gym.Env): Середовище OpenAI Gym.
        gamma (float): Коефіцієнт дисконтування.
        threshold (float): Поріг для перевірки збіжності.

    Returns:
        np.ndarray: Обчислена таблиця цінності V(s).
    """
    # Ініціалізація таблиці цінності нулями
    value_table = np.zeros(env.observation_space.n)
    
    no_of_iterations = 100000

    for i in range(no_of_iterations):
        # Зберігаємо попередню таблицю для перевірки збіжності
        updated_value_table = np.copy(value_table)
        
        # Обчислення функції цінності для кожного стану
        for state in range(env.observation_space.n):
            # 1. Вибираємо дію з поточної політики
            action = int(policy[state])
            
            # 2. Обчислюємо нову цінність V(s) за рівнянням Беллмана (Policy Evaluation Form)
            new_value = 0
            
            # env.P[state][action] містить список (trans_prob, next_state, reward_prob, done)
            for trans_prob, next_state, reward_prob, _ in env.P[state][action]:
                # V_new(s) = Sum_s' [ P(s'|s,a) * (R(s,a,s') + gamma * V_old(s')) ]
                new_value += trans_prob * (reward_prob + gamma * updated_value_table[next_state])
            
            value_table[state] = new_value

        # Перевірка збіжності: якщо різниця між старою та новою таблицями менша за поріг
        if (np.sum(np.fabs(updated_value_table - value_table)) <= threshold):
            print (f'  [Оцінка політики] Збіжність на ітерації #{i+1}.')
            break

    return value_table

# --- 3. Функція вилучення/покращення політики (Policy Improvement) ---
def extract_policy(value_table, env, gamma=1.0):
    """
    Вилучає оптимальну політику з поточної функції цінності V(s).
    Це реалізація кроку 'Покращення політики'.

    Args:
        value_table (np.ndarray): Таблиця цінності V(s).
        env (gym.Env): Середовище OpenAI Gym.
        gamma (float): Коефіцієнт дисконтування.

    Returns:
        np.ndarray: Нова (покращена) таблиця політики.
    """
    # Ініціалізація політики
    policy = np.zeros(env.observation_space.n, dtype=int)

    for state in range(env.observation_space.n):
        # Ініціалізація Q-таблиці для поточного стану
        Q_table = np.zeros(env.action_space.n)

        # Обчислення Q-значення для кожної можливої дії a
        for action in range(env.action_space.n):
            for next_sr in env.P[state][action]:
                trans_prob, next_state, reward_prob, _ = next_sr
                
                # Q(s, a) = Sum_s' [ P(s'|s,a) * (R(s,a,s') + gamma * V(s')) ]
                Q_table[action] += (trans_prob * (reward_prob + gamma * value_table[next_state]))

        # Обираємо дію, що максимізує Q-значення, як нову політику
        policy[state] = np.argmax(Q_table)

    return policy

# --- 4. Головна функція 'Ітерації за політиками' ---
def policy_iteration(env, gamma=1.0):
    """
    Виконує алгоритм Ітерації за політиками для пошуку оптимальної політики.
    """
    print("--- Початок Ітерації за політиками ---")
    
    # Ініціалізація випадкової початкової політики (дія 0 - ВЛІВО для всіх станів)
    old_policy = np.zeros(env.observation_space.n, dtype=int)
    
    no_of_iterations = 1000
    
    for i in range(no_of_iterations):
        print(f'\n[Ітерація {i+1}]')
        
        # Крок 1: Оцінка політики (Policy Evaluation)
        # Обчислюємо функцію цінності для поточної політики
        new_value_function = compute_value_function(old_policy, env, gamma)
        
        # Крок 2: Покращення політики (Policy Improvement)
        # Вилучаємо нову (покращену) політику на основі нової функції цінності
        new_policy = extract_policy(new_value_function, env, gamma)
        
        # Крок 3: Перевірка збіжності
        # Якщо політика не змінилася, ми знайшли оптимальну політику
        if (np.all(old_policy == new_policy)):
            print (f'\n--- Оптимальна політика знайдена на кроці {i+1}. ---')
            break
            
        # Якщо ні, оновлюємо політику для наступної ітерації
        old_policy = new_policy
        
    return new_policy, new_value_function

# --- 5. Запуск Програми ---

# Створюємо середовище задачі про замерзле озеро
# Використовуємо render_mode="rgb_array" для візуалізації
# desc=None, map_name="4x4", is_slippery=True - параметри за замовчуванням для 'FrozenLake-v1'
env = gym.make('FrozenLake-v1', desc=None, map_name="4x4", is_slippery=True, render_mode="rgb_array")
env.reset()

print("Середовище FrozenLake (4x4, Слизьке)")
print(f"Кількість станів (States): {env.observation_space.n}")
print(f"Кількість дій (Actions): {env.action_space.n} (0:ВЛІВО, 1:ВНИЗ, 2:ВПРАВО, 3:ВГОРУ)")

# 2 і 3. Запуск алгоритму Ітерації за політиками
# Змінено gamma на 1.0 для більшої цінності довгострокових винагород
optimal_policy, optimal_value_function = policy_iteration(env, gamma=1.0) 

# --- Результати ---
action_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}
policy_symbols = [action_map[a] for a in optimal_policy]
policy_grid = np.array(policy_symbols).reshape(4, 4)

print("\n\n--- ЗНАЙДЕНА ОПТИМАЛЬНА ПОЛІТИКА ---")
print(f"Функція цінності (V):\n{optimal_value_function.reshape(4, 4).round(4)}")
print(f"\nПолітика (Policy):\n{policy_grid}")
print("\nS: Початок, F: Лід, H: Ополонка, G: Цілі")

# 4. Візуалізація початкового та кінцевого стану з оптимальною політикою

# Візуалізація початкового стану (перша клітинка)
print("\nВізуалізація початкового стану:")
env.reset()
show_render(env.render())

# Проходимо по оптимальній політиці до фінального стану G
print("\nВізуалізація руху за оптимальною політикою до G:")
state = env.reset()[0]
done = False
steps = 0
# Збільшено максимальну кількість кроків, щоб дати більше шансів досягти цілі
max_steps = 50 

while not done and steps < max_steps:
    action = optimal_policy[state]
    print(f"Крок {steps+1}: Стан {state} -> Дія {action_map[action]}")
    
    # Виконуємо дію
    result = env.step(action)
    state, reward, terminated, truncated, info = result
    done = terminated or truncated
    steps += 1
    
    # Візуалізація кожного кроку
    # show_render(env.render()) # Закоментовано для прискорення, можна розкоментувати
    
    if done and reward > 0:
        print(f"Успіх! Досягнуто цілі G за {steps} кроків.")
        break
    elif done and reward == 0:
        print(f"Невдача. Агент впав в ополонку H за {steps} кроків.")

# Фінальна візуалізація
print("Фінальна візуалізація:")
show_render(env.render())
env.close()