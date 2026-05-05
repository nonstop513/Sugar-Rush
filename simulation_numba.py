#%%
"""
Numba优化版本的游戏模拟
关键数值计算使用numba加速
"""
import numpy as np
import random
import json
from numba import jit

# 从data.js加载配置数据
def load_game_data():
    """加载游戏配置数据"""
    try:
        with open(r'D:\IGame\Supgar Rush\data.js', 'r', encoding='utf-8') as f:
            content = f.read()
            json_str = content.replace('const data = ', '').rstrip(';')
            data = json.loads(json_str)
            return data
    except Exception as e:
        print(f"无法加载data.js: {e}")
        return None

GAME_DATA = load_game_data()

# ==================== Numba加速的核心函数 ====================

@jit(nopython=True, cache=True)
def weighted_choice_numba(weights):
    """numba优化的加权随机选择（整数权重，整数运算）"""
    total = np.sum(weights)
    r = np.random.randint(0, total)
    cumulative = 0
    for i in range(len(weights)):
        cumulative += weights[i]
        if r < cumulative:
            return i
    return len(weights) - 1

@jit(nopython=True, cache=True)
def bfs_find_connected(board, start_row, start_col, visited):
    """使用BFS查找相连的相同符号"""
    rows, cols = board.shape
    
    if visited[start_row, start_col] or board[start_row, start_col] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    
    symbol = board[start_row, start_col]
    
    # 使用数组模拟队列
    max_size = rows * cols
    queue = np.zeros((max_size, 2), dtype=np.int32)
    queue[0, 0] = start_row
    queue[0, 1] = start_col
    q_front = 0
    q_back = 1
    
    result = np.zeros((max_size, 2), dtype=np.int32)
    result_size = 0
    
    visited[start_row, start_col] = True
    
    # 四个方向：上下左右
    directions = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int32)
    
    while q_front < q_back:
        curr_r = queue[q_front, 0]
        curr_c = queue[q_front, 1]
        q_front += 1
        
        result[result_size, 0] = curr_r
        result[result_size, 1] = curr_c
        result_size += 1
        
        for d in range(4):
            next_r = curr_r + directions[d, 0]
            next_c = curr_c + directions[d, 1]
            
            if 0 <= next_r < rows and 0 <= next_c < cols:
                if not visited[next_r, next_c] and board[next_r, next_c] == symbol:
                    visited[next_r, next_c] = True
                    queue[q_back, 0] = next_r
                    queue[q_back, 1] = next_c
                    q_back += 1
    
    return result[:result_size]

@jit(nopython=True, cache=True)
def convert_my_numba(board, my_weights):
    """转换MY符号(9,10,11)为0-8，同类MY转换成相同符号"""
    rows, cols = board.shape
    
    # 预先为每种MY符号选择一个目标符号
    my_targets = np.zeros(3, dtype=np.int32)  # MY1, MY2, MY3
    for my_idx in range(min(3, len(my_weights))):
        my_targets[my_idx] = weighted_choice_numba(my_weights[my_idx])
    
    # 统一转换所有MY符号
    for i in range(rows):
        for j in range(cols):
            symbol = board[i, j]
            if 9 <= symbol <= 11:
                my_idx = symbol - 9
                if my_idx < len(my_weights):
                    board[i, j] = my_targets[my_idx]

@jit(nopython=True, cache=True)
def convert_my_numba_with_targets(board, my_targets):
    """使用预先确定的目标转换MY符号"""
    rows, cols = board.shape
    for i in range(rows):
        for j in range(cols):
            symbol = board[i, j]
            if 9 <= symbol <= 11:
                my_idx = symbol - 9
                if my_idx < len(my_targets):
                    board[i, j] = my_targets[my_idx]

@jit(nopython=True, cache=True)
def fix_c1_numba(board):
    """确保每行最多1个C1"""
    rows, cols = board.shape
    for row in range(rows):
        c1_count = 0
        for col in range(cols):
            if board[row, col] == 1:
                if c1_count > 0:
                    board[row, col] = 9
                c1_count += 1

@jit(nopython=True, cache=True)
def drop_symbols_numba(board, multipliers, fixed_mask):
    """符号垂直掉落（从上往下），跳过固定格子
    注意：只移动符号，multipliers保持在原位置（绑定在格子上）
    """
    rows, cols = board.shape
    
    # 每个reel（row）独立处理垂直掉落
    for row in range(rows):
        non_empty_symbols = np.zeros(cols, dtype=np.int32)
        count = 0
        
        # 从上往下收集非空符号（只收集符号，不收集multipliers）
        for col in range(cols):
            if not fixed_mask[row, col] and board[row, col] != 0:
                non_empty_symbols[count] = board[row, col]
                count += 1
        
        # 从下往上填充（符号掉到底部，multipliers保持在原位）
        idx = 0
        for col in range(cols - 1, -1, -1):
            if not fixed_mask[row, col]:
                if idx < count:
                    board[row, col] = non_empty_symbols[count - 1 - idx]
                    # multipliers[row, col] 保持不变！
                    idx += 1
                else:
                    board[row, col] = 0
                    # multipliers保持不变，绑定在格子位置上

@jit(nopython=True, cache=True)
def initialize_board_numba(board, reel_symbols, reel_weights):
    """使用numba加速初始化版面"""
    rows, cols = board.shape
    
    for row in range(rows):
        reel_row = reel_symbols[row]
        weight_row = reel_weights[row]
        
        start_idx = weighted_choice_numba(weight_row)
        reel_len = len(reel_row)
        
        for col in range(cols):
            symbol_value = reel_row[(start_idx + col) % reel_len]
            # 符号表现在是整数，直接使用，0视为C1
            if symbol_value == 0:
                symbol_id = 1
            else:
                symbol_id = symbol_value
            board[row, col] = symbol_id

@jit(nopython=True, cache=True)
def fill_empty_method0_numba(board, multipliers, fixed_mask, drop_table, drop_rweights):
    """填充方法0：每个reel独立加权抽取轮带起始位置，从顶部开始顺序填充"""
    rows, cols = board.shape
    
    # 每个reel（row）独立抽取轮带的一段
    for row in range(rows):
        drop_row = drop_table[row]
        drop_weight_row = drop_rweights[row]
        drop_len = len(drop_row)
        
        # 为当前reel抽取轮带的起始位置
        start_idx = weighted_choice_numba(drop_weight_row)
        offset = 0  # 轮带偏移量
        
        # 从上往下扫描，填充空位
        for col in range(cols):
            if board[row, col] == 0 and not fixed_mask[row, col]:
                # 从轮带的起始位置开始顺序取符号
                symbol_value = drop_row[(start_idx + offset) % drop_len]
                offset += 1  # 轮带向下移动一个位置
                
                # 符号表现在是整数，0视为C1
                if symbol_value == 0:
                    symbol_id = 1
                else:
                    symbol_id = symbol_value
                
                board[row, col] = symbol_id
                # multipliers保持不变，不重置

@jit(nopython=True, cache=True)
def fill_empty_method1_numba(board, multipliers, fixed_mask, drop_table, position_idx):
    """填充方法1：所有行从相同起始位置开始，按需取符号"""
    rows, cols = board.shape
    
    for row in range(rows):
        drop_row = drop_table[row]
        drop_len = len(drop_row)
        offset = 0  # 当前行的偏移量
        
        for col in range(cols):
            if board[row, col] == 0 and not fixed_mask[row, col]:
                # 使用 position_idx + offset，循环取值
                symbol_value = drop_row[(position_idx + offset) % drop_len]
                offset += 1  # 下一个空格使用下一个位置
                
                # 符号表现在是整数，0视为C1
                if symbol_value == 0:
                    symbol_id = 1
                else:
                    symbol_id = symbol_value
                
                board[row, col] = symbol_id
                # multipliers保持不变，不重置

@jit(nopython=True, cache=True)
def calculate_scores_batch(linkpoint, match_symbols, match_counts, multipliers_list):
    """批量计算分数"""
    num_matches = len(match_symbols)
    total_score = 0
    
    for i in range(num_matches):
        symbol = match_symbols[i]
        count = match_counts[i]
        mults = multipliers_list[i]
        
        # 获取基础分数
        symbol_idx = symbol - 2
        count_idx = min(count - 5, 10)
        if 0 <= symbol_idx < linkpoint.shape[0] and 0 <= count_idx < linkpoint.shape[1]:
            base_score = linkpoint[symbol_idx, count_idx]
        else:
            base_score = 0
        
        # 计算倍数（只累加乘倍>1的格子）
        all_one = True
        mult_sum = 0
        for m in mults:
            if m > 1:
                mult_sum += m
                all_one = False
        
        multiplier = 1 if all_one else mult_sum
        total_score += base_score * multiplier
    
    return total_score

@jit(nopython=True, cache=True)
def upgrade_multipliers_with_times_numba(multipliers, eliminate_times, positions_flat, num_positions):
    """升级消除格子的倍数（基于消除次数：第1次保持1，第2次起×2）"""
    for i in range(num_positions):
        row = positions_flat[i, 0]
        col = positions_flat[i, 1]
        eliminate_times[row, col] += 1  # 增加消除次数
        times = eliminate_times[row, col]
        
        if times == 1:
            multipliers[row, col] = 1  # 第1次消除保持1
        elif times >= 2:
            # 第2次: 1→2, 第3次: 2→4, 第4次: 4→8...
            current = multipliers[row, col]
            if current < 1024:
                multipliers[row, col] = min(current * 2, 1024)

@jit(nopython=True, cache=True)
def upgrade_multipliers_numba(multipliers, positions_flat, num_positions):
    """升级消除格子的倍数（numba优化）"""
    for i in range(num_positions):
        row = positions_flat[i, 0]
        col = positions_flat[i, 1]
        current = multipliers[row, col]
        if current < 1024:
            multipliers[row, col] = min(current * 2, 1024)

@jit(nopython=True, cache=True)
def calculate_match_score_numba(linkpoint, board, multipliers, positions_flat, num_positions):
    """计算单个匹配的分数并升级倍数（numba优化）"""
    if num_positions == 0:
        return 0, 0, 1
    
    # 获取符号和计数
    symbol = board[positions_flat[0, 0], positions_flat[0, 1]]
    count = num_positions
    
    # 获取基础分数
    symbol_idx = symbol - 2
    count_idx = min(count - 5, 10)
    if 0 <= symbol_idx < linkpoint.shape[0] and 0 <= count_idx < linkpoint.shape[1]:
        base_score = linkpoint[symbol_idx, count_idx]
    else:
        base_score = 0
    
    # 计算倍数（只累加乘倍>1的格子）
    all_one = True
    mult_sum = 0
    for i in range(num_positions):
        m = multipliers[positions_flat[i, 0], positions_flat[i, 1]]
        if m > 1:
            mult_sum += m
            all_one = False
    
    multiplier = 1 if all_one else mult_sum
    final_score = base_score * multiplier
    
    return base_score, multiplier, final_score

@jit(nopython=True, cache=True)
def clear_positions_numba(board, positions_flat, num_positions):
    """清除指定位置的符号（numba优化）"""
    for i in range(num_positions):
        board[positions_flat[i, 0], positions_flat[i, 1]] = 0

@jit(nopython=True, cache=True)
def find_all_matches_numba(board):
    """查找所有需要消除的符号组（5个或以上相连）- numba优化"""
    rows, cols = board.shape
    visited = np.zeros((rows, cols), dtype=np.bool_)
    
    # 最多可能有 rows*cols 个匹配
    max_matches = rows * cols
    match_symbols = np.zeros(max_matches, dtype=np.int32)
    match_counts = np.zeros(max_matches, dtype=np.int32)
    # 存储所有匹配位置（扁平化）
    all_positions = np.zeros((max_matches * rows * cols, 2), dtype=np.int32)
    position_starts = np.zeros(max_matches, dtype=np.int32)
    
    num_matches = 0
    total_positions = 0
    
    for i in range(rows):
        for j in range(cols):
            if not visited[i, j] and board[i, j] != 0:
                connected = bfs_find_connected(board, i, j, visited)
                
                if len(connected) >= 5:
                    match_symbols[num_matches] = board[i, j]
                    match_counts[num_matches] = len(connected)
                    position_starts[num_matches] = total_positions
                    
                    # 保存位置
                    for k in range(len(connected)):
                        all_positions[total_positions + k, 0] = connected[k, 0]
                        all_positions[total_positions + k, 1] = connected[k, 1]
                    
                    total_positions += len(connected)
                    num_matches += 1
    
    return num_matches, match_symbols[:num_matches], match_counts[:num_matches], all_positions[:total_positions], position_starts[:num_matches]
    
@jit(nopython=True, cache=True)
def process_all_matches_numba(board, multipliers, eliminate_times, fixed_mask, linkpoint, match_symbols, match_counts, 
                               all_positions, position_starts, num_matches, is_super_free=False):
    """处理所有匹配：计算分数、升级倍数、清除符号、解除固定格子（numba优化）
    
    Args:
        is_super_free: SuperFreeGame模式，第1次消除给×2而不是×1
    """
    total_score = 0
    base_scores = np.zeros(num_matches, dtype=np.int32)
    multipliers_out = np.zeros(num_matches, dtype=np.int32)
    final_scores = np.zeros(num_matches, dtype=np.int32)
    
    for match_idx in range(num_matches):
        symbol = match_symbols[match_idx]
        count = match_counts[match_idx]
        
        # 获取这个匹配的位置范围
        start_pos = position_starts[match_idx]
        if match_idx < num_matches - 1:
            end_pos = position_starts[match_idx + 1]
        else:
            end_pos = len(all_positions)
        
        # 获取基础分数
        symbol_idx = symbol - 2
        count_idx = min(count - 5, 10)
        if 0 <= symbol_idx < linkpoint.shape[0] and 0 <= count_idx < linkpoint.shape[1]:
            base_score = linkpoint[symbol_idx, count_idx]
        else:
            base_score = 0
        
        # 计算倍数（只累加乘倍>1的格子）
        all_one = True
        mult_sum = 0
        for pos_idx in range(start_pos, end_pos):
            m = multipliers[all_positions[pos_idx, 0], all_positions[pos_idx, 1]]
            if m > 1:
                mult_sum += m
                all_one = False
        
        multiplier = 1 if all_one else mult_sum
        final_score = base_score * multiplier
        
        # 升级倍数：基于消除次数
        # 普通模式：第1次→×1，第2次→×2，第3次→×4...
        # SuperFreeGame：初始×2，第1次→×4，第2次→×8，第3次→×16...
        for pos_idx in range(start_pos, end_pos):
            row = all_positions[pos_idx, 0]
            col = all_positions[pos_idx, 1]
            eliminate_times[row, col] += 1  # 增加消除次数
            times = eliminate_times[row, col]
            
            if times == 1:
                if is_super_free:
                    # SuperFreeGame第1次消除：×2 → ×4
                    current = multipliers[row, col]
                    if current < 1024:
                        multipliers[row, col] = min(current * 2, 1024)
                else:
                    # 普通模式第1次消除：设为×1
                    multipliers[row, col] = 1
            elif times >= 2:
                current = multipliers[row, col]
                if current < 1024:
                    multipliers[row, col] = min(current * 2, 1024)
        
        # 清除符号并解除固定状态
        for pos_idx in range(start_pos, end_pos):
            row = all_positions[pos_idx, 0]
            col = all_positions[pos_idx, 1]
            board[row, col] = 0
            fixed_mask[row, col] = False  # 解除固定格子
        
        base_scores[match_idx] = base_score
        multipliers_out[match_idx] = multiplier
        final_scores[match_idx] = final_score
        total_score += final_score
    
    return total_score, base_scores, multipliers_out, final_scores

# ==================== 游戏类（使用numba加速函数）====================

class Game7x7:
    def __init__(self, symbols=None, linkpoint=None, reel_set=None, drop_set=None, is_free_game=False, is_super_free_game=False):
        """初始化7x7游戏
        
        Args:
            symbols: 符号列表
            linkpoint: 得分表
            reel_set: 指定使用的Reel参数集
            drop_set: 指定使用的Drop参数集
            is_free_game: 是否为Free Game模式（使用FreeGame参数，乘倍累积）
            is_super_free_game: 是否为Super Free Game模式（使用SuperFreeGame参数，倍数从×2开始）
        """
        self.rows = 7
        self.cols = 7
        self.symbols = symbols if symbols else list(range(2, 9))
        self.board = np.zeros((self.rows, self.cols), dtype=np.int32)
        # SuperFreeGame初始倍数为×2，普通模式为×1
        initial_multiplier = 2 if is_super_free_game else 1
        self.multipliers = np.full((self.rows, self.cols), initial_multiplier, dtype=np.int32)
        self.eliminate_times = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.fixed_mask = np.zeros((self.rows, self.cols), dtype=np.bool_)
        self.score = 0
        self.fixed_cells = set()
        self.is_free_game = is_free_game  # Free Game模式标志
        self.is_super_free_game = is_super_free_game  # Super Free Game模式标志
        
        # 2×2统计
        self.eliminate_trigger_count = 0  # 触发判断次数
        self.eliminate_success_count = 0  # 成功放置次数
        self.eliminate_fail_count = 0     # 放置失败次数（无法放置任何block）
        self.score_before_eliminate = 0   # 触发2×2前的得分
        self.score_from_eliminate = 0     # 2×2带来的额外得分
        
        # 选择使用的Reel参数集
        if reel_set is None:
            self.reel_set = self.select_reel_by_weight()
        else:
            self.reel_set = reel_set
        
        # 选择使用的Drop参数集
        if drop_set is None:
            self.drop_set = self.select_drop_by_weight(eliminate_count=0)
        else:
            self.drop_set = drop_set
        
        # 加载linkpoint得分表
        if linkpoint is None:
            if GAME_DATA and 'linkpoint' in GAME_DATA:
                self.linkpoint = np.array(GAME_DATA['linkpoint'], dtype=np.int32)
            else:
                self.linkpoint = np.array([
                    [10000, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
                    [15000, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65],
                    [20000, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
                    [25000, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
                    [30000, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
                    [35000, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85],
                    [40000, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90],
                ], dtype=np.int32)
        else:
            self.linkpoint = np.array(linkpoint, dtype=np.int32)
        
        self.load_reel_data()
        self.load_drop_data()
        self.load_eliminate_data()
        self.eliminate_count = 0
    
    def select_reel_by_weight(self):
        """按照ReelWeight权重选择使用哪一套参数(1-5)"""
        if self.is_super_free_game:
            weight_key = 'SuperFreeReelWeight'
        elif self.is_free_game:
            weight_key = 'FreeReelWeight'
        else:
            weight_key = 'ReelWeight'
        
        if GAME_DATA and weight_key in GAME_DATA:
            # 将权重转为整数（乘以10000保持精度）
            reel_weights = np.array(GAME_DATA[weight_key], dtype=np.float32)
            reel_weights = (reel_weights * 10000).astype(np.int32)
            idx = weighted_choice_numba(reel_weights)
            return idx + 1
        else:
            return random.randint(1, 5)
    
    def select_drop_by_weight(self, eliminate_count=0):
        """按照DropWeight权重选择使用哪一套掉落参数(1-6)
        
        Args:
            eliminate_count: 当前消除次数，用于选择权重行
                - 1~3次: 使用第0行
                - 4~6次: 使用第1行
                - 7~9次: 使用第2行
                - 10+次: 使用第3行
        """
        if self.is_super_free_game:
            weight_key = 'SuperFreeDropWeight'
        elif self.is_free_game:
            weight_key = 'FreeDropWeight'
        else:
            weight_key = 'DropWeight'
        
        if GAME_DATA and weight_key in GAME_DATA:
            drop_weights_2d = np.array(GAME_DATA[weight_key], dtype=np.float32)
            
            # 根据消除次数选择对应的权重行
            if eliminate_count <= 0:
                row_idx = 0  # 初始化时使用第0行
            elif 1 <= eliminate_count <= 3:
                row_idx = 0
            elif 4 <= eliminate_count <= 6:
                row_idx = 1
            elif 7 <= eliminate_count <= 9:
                row_idx = 2
            else:  # 10+
                row_idx = 3
            
            # 获取对应行的权重
            drop_weights = drop_weights_2d[row_idx]
            drop_weights = (drop_weights * 10000).astype(np.int32)
            idx = weighted_choice_numba(drop_weights)
            return idx + 1
        else:
            return random.randint(1, 6)
    
    def load_reel_data(self):
        """加载对应reel_set的数据"""
        if GAME_DATA:
            if self.is_super_free_game:
                prefix = 'SuperFreeGame'
            elif self.is_free_game:
                prefix = 'FreeGame'
            else:
                prefix = 'baseGame'
            reel_key = f'{prefix}Symbol{self.reel_set}'
            weight_key = f'{prefix}SymbolWeight{self.reel_set}'
            my_key = f'{prefix}MY{self.reel_set}'
            
            # 符号表转为int32
            self.reel_symbols = np.array(GAME_DATA.get(reel_key, []), dtype=np.int32)
            # 权重转为整数（乘以10000保持精度）
            reel_weights = np.array(GAME_DATA.get(weight_key, []), dtype=np.float32)
            self.reel_weights = (reel_weights * 10000).astype(np.int32)
            my_weights = np.array(GAME_DATA.get(my_key, []), dtype=np.float32)
            self.my_weights = (my_weights * 10000).astype(np.int32)
        else:
            self.reel_symbols = None
            self.reel_weights = None
            self.my_weights = None
    
    def load_drop_data(self):
        """加载对应drop_set的掉落数据"""
        if GAME_DATA:
            if self.is_super_free_game:
                prefix = 'SuperFreeGameDrop'
            elif self.is_free_game:
                prefix = 'FreeGameDrop'
            else:
                prefix = 'BaseGameDrop'
            drop_key = f'{prefix}{self.drop_set}'
            drop_rweight_key = f'{prefix}RWeight{self.drop_set}'
            drop_pweight_key = f'{prefix}PWeight{self.drop_set}'
            drop_method_key = f'{prefix}method{self.drop_set}'
            drop_my_key = f'{prefix}My{self.drop_set}'
            
            # 符号表转为int32
            self.drop_symbol_table = np.array(GAME_DATA.get(drop_key, []), dtype=np.int32)
            # 权重转为整数（乘以10000保持精度）
            drop_rweights = np.array(GAME_DATA.get(drop_rweight_key, []), dtype=np.float32)
            self.drop_rweights = (drop_rweights * 10000).astype(np.int32)
            drop_pweights = np.array(GAME_DATA.get(drop_pweight_key, []), dtype=np.float32)
            self.drop_pweights = (drop_pweights * 10000).astype(np.int32)
            drop_method_weights = np.array(GAME_DATA.get(drop_method_key, []), dtype=np.float32)
            self.drop_method_weights = (drop_method_weights * 10000).astype(np.int32)
            drop_my_weights = np.array(GAME_DATA.get(drop_my_key, []), dtype=np.float32)
            self.drop_my_weights = (drop_my_weights * 10000).astype(np.int32)
        else:
            self.drop_symbol_table = None
            self.drop_rweights = None
            self.drop_pweights = None
            self.drop_method_weights = None
            self.drop_my_weights = None
    
    def load_eliminate_data(self):
        """加载Eliminate特色数据"""
        if GAME_DATA:
            # 根据游戏模式选择参数前缀
            if self.is_super_free_game:
                prefix = 'SuperFree'
            elif self.is_free_game:
                prefix = 'Free'
            else:
                prefix = ''
            
            # 权重转为整数（乘以10000保持精度）
            eliminate_trigger = np.array(GAME_DATA.get(f'{prefix}Eliminate', []), dtype=np.float32)
            self.eliminate_trigger = (eliminate_trigger * 10000).astype(np.int32)
            eliminate_time = np.array(GAME_DATA.get(f'{prefix}EliminateTime', []), dtype=np.float32)
            self.eliminate_time = (eliminate_time * 10000).astype(np.int32)
            eliminate_symbol = np.array(GAME_DATA.get(f'{prefix}EliminateSymbol', []), dtype=np.float32)
            self.eliminate_symbol = (eliminate_symbol * 10000).astype(np.int32)
        else:
            self.eliminate_trigger = None
            self.eliminate_time = None
            self.eliminate_symbol = None
    
    def initialize_board(self):
        """初始化游戏版面，使用加权抽取（numba加速）"""
        if self.reel_symbols is None or self.reel_weights is None:
            for i in range(self.rows):
                for j in range(self.cols):
                    self.board[i][j] = random.choice(self.symbols)
        else:
            # 使用numba加速初始化
            initialize_board_numba(self.board, self.reel_symbols, self.reel_weights)
            
            if self.my_weights is not None and len(self.my_weights) > 0:
                convert_my_numba(self.board, self.my_weights)
            
            # 确保每行最多1个C1
            fix_c1_numba(self.board)
        
        # Base Game才重置倍数，Free Game和SuperFreeGame保留倍数（与HTML逻辑一致）
        if not self.is_free_game and not self.is_super_free_game:
            self.multipliers[:] = 1
        
        return self.board
    
    def find_connected_symbols(self, row, col, visited):
        """使用BFS查找从(row, col)开始的所有相连相同符号（numba加速）"""
        connected_array = bfs_find_connected(self.board, row, col, visited)
        return [(int(connected_array[i, 0]), int(connected_array[i, 1])) for i in range(len(connected_array))]
    
    def find_all_matches(self):
        """查找所有需要消除的符号组（5个或以上相连）- 使用numba加速"""
        num_matches, match_symbols, match_counts, all_positions, position_starts = find_all_matches_numba(self.board)
        
        if num_matches == 0:
            return []
        
        # 转换为原格式以兼容现有代码
        matches = []
        for i in range(num_matches):
            start_pos = position_starts[i]
            if i < num_matches - 1:
                end_pos = position_starts[i + 1]
            else:
                end_pos = len(all_positions)
            
            positions = [(int(all_positions[j, 0]), int(all_positions[j, 1])) 
                        for j in range(start_pos, end_pos)]
            
            matches.append((int(match_symbols[i]), int(match_counts[i]), positions))
        
        return matches
    
    def find_all_matches_fast(self):
        """快速查找所有匹配（返回numba格式，用于批处理）"""
        return find_all_matches_numba(self.board)
    
    def calculate_multiplier(self, positions):
        """计算消除倍数"""
        multipliers = [self.multipliers[r, c] for r, c in positions]
        
        if all(m == 1 for m in multipliers):
            return 1
        
        return sum(multipliers)
    
    def get_base_score(self, symbol, count):
        """从linkpoint获取基础分数"""
        symbol_idx = symbol - 2
        count_idx = min(count - 5, 10)
        
        if 0 <= symbol_idx < len(self.linkpoint) and 0 <= count_idx < len(self.linkpoint[0]):
            return int(self.linkpoint[symbol_idx, count_idx])
        return 0
    
    def upgrade_multipliers(self, positions):
        """升级消除格子的倍数"""
        for row, col in positions:
            current = self.multipliers[row, col]
            if current < 1024:
                self.multipliers[row, col] = min(current * 2, 1024)
    
    def remove_symbols_and_score(self, matches):
        """消除符号并计算得分（numba加速）"""
        total_removed = 0
        total_score = 0
        details = []
        
        for symbol, count, positions in matches:
            # 转换positions为numpy数组
            positions_array = np.array(positions, dtype=np.int32)
            
            # 使用numba计算分数
            base_score, multiplier, final_score = calculate_match_score_numba(
                self.linkpoint, self.board, self.multipliers, 
                positions_array, len(positions)
            )
            
            # 升级倍数
            upgrade_multipliers_numba(self.multipliers, positions_array, len(positions))
            
            # 清除符号
            clear_positions_numba(self.board, positions_array, len(positions))
            
            total_removed += len(positions)
            total_score += final_score
            
            details.append({
                'symbol': f'M{symbol-1}',
                'count': count,
                'base_score': base_score,
                'multiplier': multiplier,
                'final_score': final_score,
                'positions': positions
            })
        
        return total_removed, total_score, details
    
    def remove_symbols_and_score_fast(self, num_matches, match_symbols, match_counts, 
                                       all_positions, position_starts):
        """快速批处理版本：消除符号并计算得分（完全numba优化）"""
        if num_matches == 0:
            return 0, 0, []
        
        total_score, base_scores, multipliers, final_scores = process_all_matches_numba(
            self.board, self.multipliers, self.eliminate_times, self.fixed_mask, self.linkpoint,
            match_symbols, match_counts, all_positions, position_starts, num_matches, self.is_super_free_game
        )
        
        total_removed = np.sum(match_counts)
        
        # 构建详情（用于调试/记录）
        details = []
        for i in range(num_matches):
            start_pos = position_starts[i]
            if i < num_matches - 1:
                end_pos = position_starts[i + 1]
            else:
                end_pos = len(all_positions)
            
            positions = [(int(all_positions[j, 0]), int(all_positions[j, 1])) 
                        for j in range(start_pos, end_pos)]
            
            details.append({
                'symbol': f'M{int(match_symbols[i])-1}',
                'count': int(match_counts[i]),
                'base_score': int(base_scores[i]),
                'multiplier': int(multipliers[i]),
                'final_score': int(final_scores[i]),
                'positions': positions
            })
        
        return int(total_removed), int(total_score), details
    
    def drop_symbols(self):
        """让符号向下掉落填补空位（numba加速）"""
        drop_symbols_numba(self.board, self.multipliers, self.fixed_mask)
    
    def fill_empty_spaces(self):
        """用新符号填充空位，使用掉落参数（numba加速）"""
        if self.drop_symbol_table is None or self.drop_method_weights is None:
            for i in range(self.rows):
                for j in range(self.cols):
                    if self.board[i, j] == 0 and not self.fixed_mask[i, j]:
                        self.board[i, j] = random.choice(self.symbols)
                        self.multipliers[i, j] = 1
        else:
            # 每次填充都重新选择drop_set（1-6），根据当前消除次数
            self.drop_set = self.select_drop_by_weight(self.eliminate_count)
            self.load_drop_data()
            
            # 选择填充方法
            drop_method = weighted_choice_numba(self.drop_method_weights)
            
            if drop_method == 0:
                # 使用numba加速的方法0
                fill_empty_method0_numba(self.board, self.multipliers, self.fixed_mask,
                                        self.drop_symbol_table, self.drop_rweights)
            else:
                # 使用numba加速的方法1
                position_idx = weighted_choice_numba(self.drop_pweights)
                fill_empty_method1_numba(self.board, self.multipliers, self.fixed_mask,
                                        self.drop_symbol_table, position_idx)
            
            # 本次填充：为每种MY符号选择一个统一的转换目标
            if self.drop_my_weights is not None and len(self.drop_my_weights) > 0:
                my_targets = np.zeros(3, dtype=np.int32)
                for my_idx in range(min(3, len(self.drop_my_weights))):
                    my_targets[my_idx] = weighted_choice_numba(self.drop_my_weights[my_idx])
                convert_my_numba_with_targets(self.board, my_targets)
            
            fix_c1_numba(self.board)
    
    def process_cascades(self):
        """处理连锁消除（使用快速numba版本）"""
        cascade_count = 0
        total_removed = 0
        total_score = 0
        all_details = []
        first_eliminate_triggered = False  # 标记是否已触发过2×2
        
        while True:
            # 使用快速版本查找匹配
            num_matches, match_symbols, match_counts, all_positions, position_starts = self.find_all_matches_fast()
            
            if num_matches == 0:
                # 只在第一次触发2×2前记录分数
                if not first_eliminate_triggered:
                    self.score_before_eliminate = total_score
                    first_eliminate_triggered = True
                
                if self.try_eliminate_feature():
                    continue
                else:
                    break
            
            # 使用快速版本处理匹配
            removed, score, details = self.remove_symbols_and_score_fast(
                num_matches, match_symbols, match_counts, all_positions, position_starts
            )
            
            total_removed += removed
            total_score += score
            cascade_count += 1
            self.eliminate_count += 1
            
            all_details.append({
                'cascade': cascade_count,
                'matches': details
            })
            
            self.drop_symbols()
            self.fill_empty_spaces()
        
        return cascade_count, total_removed, total_score, all_details
    
    def play_round(self, keep_multipliers=False):
        """执行一轮游戏
        
        Args:
            keep_multipliers: 是否保留倍数（Free Game模式下为True）
        """
        self.eliminate_count = 0
        self.fixed_cells.clear()
        self.fixed_mask[:] = False
        
        if not keep_multipliers:
            self.multipliers[:] = 1  # Base Game: 每spin重置倍数
            self.eliminate_times[:] = 0  # Base Game: 每spin重置消除次数
        # Free Game: 保留multipliers和eliminate_times
        
        cascade_count, total_removed, round_score, details = self.process_cascades()
        self.score += round_score
        
        return cascade_count, total_removed, round_score, details
    
    def try_eliminate_feature(self):
        """尝试触发Eliminate特色"""
        if self.eliminate_trigger is None or self.eliminate_time is None or self.eliminate_symbol is None:
            return False
        
        # eliminate_count决定使用哪一列的权重
        if self.eliminate_count == 0:
            col_idx = 0
        elif 1 <= self.eliminate_count <= 3:
            col_idx = 1
        elif 4 <= self.eliminate_count <= 6:
            col_idx = 2
        elif 7 <= self.eliminate_count <= 9:
            col_idx = 3
        else:
            col_idx = 4
        
        # eliminate_trigger是2行×5列: [触发权重行, 不触发权重行]
        if col_idx >= self.eliminate_trigger.shape[1]:
            return False
        
        # 构建权重数组: [触发权重, 不触发权重]
        weights = np.array([
            self.eliminate_trigger[0, col_idx],  # 触发权重
            self.eliminate_trigger[1, col_idx]   # 不触发权重
        ], dtype=np.int32)
        
        if weighted_choice_numba(weights) != 0:  # 索引0=触发
            return False
        
        # 记录触发判断
        self.eliminate_trigger_count += 1
        
        num_blocks = weighted_choice_numba(self.eliminate_time) + 1
        
        placed_blocks = 0
        max_attempts = 100
        attempts = 0
        occupied_cells = set(self.fixed_cells)
        
        while placed_blocks < num_blocks and attempts < max_attempts:
            attempts += 1
            
            start_row = random.randint(0, self.rows - 2)
            start_col = random.randint(0, self.cols - 2)
            
            block_cells = [(start_row + dr, start_col + dc) for dr in range(2) for dc in range(2)]
            if any(cell in occupied_cells for cell in block_cells):
                continue
            
            has_c1 = any(self.board[r, c] == 1 for r, c in block_cells)
            if has_c1:
                continue
            
            symbol_id = weighted_choice_numba(self.eliminate_symbol)
            
            if placed_blocks == 0:
                adjacent_positions = [
                    (start_row - 1, start_col), (start_row - 1, start_col + 1),
                    (start_row + 2, start_col), (start_row + 2, start_col + 1),
                    (start_row, start_col - 1), (start_row + 1, start_col - 1),
                    (start_row, start_col + 2), (start_row + 1, start_col + 2)
                ]
                
                has_adjacent = False
                for nr, nc in adjacent_positions:
                    if (0 <= nr < self.rows and 0 <= nc < self.cols and 
                        self.board[nr, nc] == symbol_id):
                        has_adjacent = True
                        break
                
                if not has_adjacent:
                    continue
            
            for dr in range(2):
                for dc in range(2):
                    r, c = start_row + dr, start_col + dc
                    self.board[r, c] = symbol_id
                    occupied_cells.add((r, c))
                    self.fixed_cells.add((r, c))
                    self.fixed_mask[r, c] = True
            
            placed_blocks += 1
        
        # 记录结果
        if placed_blocks > 0:
            self.eliminate_success_count += 1
        else:
            self.eliminate_fail_count += 1
        
        return placed_blocks > 0

# ==================== 主函数 ====================

def basegame(rounds):
    """
    运行指定次数的基础游戏（numba优化版）
    rounds: 游戏轮数
    返回: (每轮的分数列表, 每轮结束时的C1数量列表, 每轮初始版面的C1数量列表)
    """
    scores = np.zeros(rounds, dtype=np.int64)
    c1_counts = np.zeros(rounds, dtype=np.int32)
    initial_c1_counts = np.zeros(rounds, dtype=np.int32)  # 新增：初始版面C1数量
    
    # 预先创建一个游戏实例来触发numba编译
    if rounds > 0:
        print("预热numba编译...")
        warmup_game = Game7x7()
        warmup_game.initialize_board()
        warmup_game.play_round()
        print("编译完成，开始模拟...\n")
    
    # 创建一个可重用的游戏实例，避免重复初始化
    game = Game7x7()
    
    # 初始化统计变量
    total_trigger_count = 0
    total_success_count = 0
    total_fail_count = 0
    games_with_eliminate = []  # 触发2×2的游戏得分
    games_without_eliminate = []  # 未触发2×2的游戏得分
    
    for i in range(rounds):
        # 重置游戏状态
        game.board[:] = 0
        game.multipliers[:] = 1
        game.fixed_mask[:] = False
        game.fixed_cells.clear()
        game.score = 0
        game.eliminate_count = 0
        game.eliminate_trigger_count = 0
        game.eliminate_success_count = 0
        game.eliminate_fail_count = 0
        game.score_before_eliminate = 0
        game.score_from_eliminate = 0
        
        # 每轮重新选择参数集（保持随机性）
        game.reel_set = game.select_reel_by_weight()
        game.drop_set = game.select_drop_by_weight(eliminate_count=0)
        game.load_reel_data()
        game.load_drop_data()
        
        # 初始化并游戏
        game.initialize_board()
        initial_c1_counts[i] = np.sum(game.board == 1)  # 记录初始版面C1数量
        cascade, removed, score, details = game.play_round()
        
        scores[i] = score
        c1_counts[i] = np.sum(game.board == 1)  # 记录消除结束后C1数量
        
        # 累积统计
        total_trigger_count += game.eliminate_trigger_count
        total_success_count += game.eliminate_success_count
        total_fail_count += game.eliminate_fail_count
        
        # 分类统计
        if game.eliminate_success_count > 0:
            games_with_eliminate.append({
                'total_score': score,
                'score_before': game.score_before_eliminate,
                'score_after': score - game.score_before_eliminate
            })
        else:
            games_without_eliminate.append(score)
        
        # 显示进度
        if rounds >= 1000 and (i + 1) % 1000 == 0:
            print(f"完成 {i + 1}/{rounds} 轮...")
    
    # 输出2×2统计
    print("\n=== 2×2 Eliminate Feature 统计 ===")
    print(f"触发判断次数: {total_trigger_count}")
    print(f"成功放置次数: {total_success_count}")
    print(f"放置失败次数: {total_fail_count}")
    if total_trigger_count > 0:
        fail_rate = (total_fail_count / total_trigger_count) * 100
        print(f"失败率: {fail_rate:.2f}%")
        print(f"平均每轮触发: {total_trigger_count / rounds:.2f} 次")
    
    print("\n--- 分类统计 ---")
    print(f"触发2×2的游戏数: {len(games_with_eliminate)}")
    print(f"未触发2×2的游戏数: {len(games_without_eliminate)}")
    
    if games_with_eliminate:
        avg_total_with = np.mean([g['total_score'] for g in games_with_eliminate])
        avg_before = np.mean([g['score_before'] for g in games_with_eliminate])
        avg_after = np.mean([g['score_after'] for g in games_with_eliminate])
        print(f"\n触发2×2的游戏:")
        print(f"  平均总得分: {avg_total_with:.2f}")
        print(f"  平均触发前得分: {avg_before:.2f}")
        print(f"  平均2×2后增加: {avg_after:.2f}")
    
    if games_without_eliminate:
        avg_without = np.mean(games_without_eliminate)
        print(f"\n未触发2×2的游戏:")
        print(f"  平均得分: {avg_without:.2f}")
    
    if games_with_eliminate and games_without_eliminate:
        avg_total_with = np.mean([g['total_score'] for g in games_with_eliminate])
        avg_without = np.mean(games_without_eliminate)
        diff = avg_without - avg_total_with
        print(f"\n差异: 未触发比触发高 {diff:.2f} 分")
    
    print("=" * 40)
    
    return scores, c1_counts, initial_c1_counts

def freegame(initial_spins, rounds):
    """
    运行指定次数的Free Game模拟（numba优化版）
    
    Args:
        initial_spins: 每场Free Game的初始spin次数
        rounds: 模拟的Free Game场次
    
    Returns:
        (total_scores, total_spins): 
            - total_scores: 每场Free Game的总得分数组
            - total_spins: 每场Free Game的总spin数数组
    
    Free Game规则:
        - 乘倍在整场Free Game期间累积保留
        - 每次spin结束检查C1数量，获得额外spin:
          * 3个C1: +10次spin
          * 4个C1: +12次spin
          * 5个C1: +15次spin
          * 6个C1: +20次spin
          * 7个C1: +30次spin
    """
    total_scores = np.zeros(rounds, dtype=np.int64)
    total_spins = np.zeros(rounds, dtype=np.int32)
    
    # 预热numba编译
    if rounds > 0:
        print("预热numba编译（Free Game模式）...")
        warmup_game = Game7x7(is_free_game=True)
        warmup_game.initialize_board()
        warmup_game.play_round(keep_multipliers=True)
        print("编译完成，开始Free Game模拟...\n")
    
    # Retrigger规则: C1数量 -> 额外spin数
    retrigger_map = {3: 10, 4: 12, 5: 15, 6: 20, 7: 30}
    
    for round_idx in range(rounds):
        # 创建Free Game实例
        game = Game7x7(is_free_game=True)
        
        # 初始化：乘倍在整场Free Game开始时为1
        game.multipliers[:] = 1
        game.eliminate_times[:] = 0
        
        remaining_spins = initial_spins
        total_score = 0
        spin_count = 0
        
        while remaining_spins > 0:
            # 重置游戏状态（但保留multipliers）
            game.board[:] = 0
            game.fixed_mask[:] = False
            game.fixed_cells.clear()
            game.eliminate_count = 0
            
            # 每次spin重新选择参数集
            game.reel_set = game.select_reel_by_weight()
            game.drop_set = game.select_drop_by_weight(eliminate_count=0)
            game.load_reel_data()
            game.load_drop_data()
            
            # 初始化版面并游戏（保留multipliers）
            game.initialize_board()
            cascade, removed, score, details = game.play_round(keep_multipliers=True)
            
            total_score += score
            spin_count += 1
            remaining_spins -= 1
            
            # 检查C1数量，判断是否retrigger
            c1_count = int(np.sum(game.board == 1))
            if c1_count in retrigger_map:
                extra_spins = retrigger_map[c1_count]
                remaining_spins += extra_spins
        
        total_scores[round_idx] = total_score
        total_spins[round_idx] = spin_count
        
        # 显示进度
        if rounds >= 100 and (round_idx + 1) % 100 == 0:
            print(f"完成 {round_idx + 1}/{rounds} 场Free Game...")
    
    return total_scores, total_spins

def superfreegame(initial_spins=10,rounds=1000):
    """模拟Super Free Game（倍数从×2开始）
    
    Args:
        rounds: 模拟场数
        initial_spins: 初始spin数（默认10）
    
    Returns:
        total_scores: 每场游戏的总分数
        total_spins: 每场游戏的总spin数
    
    Super Free Game规则:
        - 倍数从×2开始（而不是×1）
        - 乘倍在整场Super Free Game期间累积保留
        - 每次spin结束检查C1数量，获得额外spin:
          * 3个C1: +10次spin
          * 4个C1: +12次spin
          * 5个C1: +15次spin
          * 6个C1: +20次spin
          * 7个C1: +30次spin
    """
    total_scores = np.zeros(rounds, dtype=np.int64)
    total_spins = np.zeros(rounds, dtype=np.int32)
    
    # 预热numba编译
    if rounds > 0:
        print("预热numba编译（Super Free Game模式）...")
        warmup_game = Game7x7(is_super_free_game=True)
        warmup_game.initialize_board()
        warmup_game.play_round(keep_multipliers=True)
        print("编译完成，开始Super Free Game模拟...\n")
    
    # Retrigger规则: C1数量 -> 额外spin数
    retrigger_map = {3: 10, 4: 12, 5: 15, 6: 20, 7: 30}
    
    for round_idx in range(rounds):
        # 创建Super Free Game实例
        game = Game7x7(is_super_free_game=True)
        
        # 初始化：倍数从×2开始（SuperFreeGame特色）
        game.multipliers[:] = 2
        game.eliminate_times[:] = 0
        
        remaining_spins = initial_spins
        total_score = 0
        spin_count = 0
        
        while remaining_spins > 0:
            # 重置游戏状态（但保留multipliers）
            game.board[:] = 0
            game.fixed_mask[:] = False
            game.fixed_cells.clear()
            game.eliminate_count = 0
            
            # 每次spin重新选择参数集
            game.reel_set = game.select_reel_by_weight()
            game.drop_set = game.select_drop_by_weight(eliminate_count=0)
            game.load_reel_data()
            game.load_drop_data()
            
            # 初始化版面并游戏（保留multipliers）
            game.initialize_board()
            cascade, removed, score, details = game.play_round(keep_multipliers=True)
            
            total_score += score
            spin_count += 1
            remaining_spins -= 1
            
            # 检查C1数量，判断是否retrigger
            c1_count = int(np.sum(game.board == 1))
            if c1_count in retrigger_map:
                extra_spins = retrigger_map[c1_count]
                remaining_spins += extra_spins
        
        total_scores[round_idx] = total_score
        total_spins[round_idx] = spin_count
        
        # 显示进度
        if rounds >= 100 and (round_idx + 1) % 100 == 0:
            print(f"完成 {round_idx + 1}/{rounds} 场Super Free Game...")
    
    return total_scores, total_spins
# %%
