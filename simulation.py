#%%
import numpy as np
import random
from collections import deque
import json

# 从data.js加载配置数据
def load_game_data():
    """加载游戏配置数据"""
    try:
        with open(r'D:\IGame\Supgar Rush\data.js', 'r', encoding='utf-8') as f:
            content = f.read()
            # 移除 "const data = " 和结尾的 ";"
            json_str = content.replace('const data = ', '').rstrip(';')
            data = json.loads(json_str)
            return data
    except Exception as e:
        print(f"无法加载data.js: {e}")
        return None

# 加载游戏数据
GAME_DATA = load_game_data()

class Game7x7:
    def __init__(self, symbols=None, linkpoint=None, reel_set=None, drop_set=None):
        """
        初始化7x7游戏
        symbols: 可用符号列表，默认为 [2,3,4,5,6,7,8] 对应 M1-M7
        linkpoint: 得分表，7x11矩阵，每行对应M1-M7，每列对应5-15+个相连符号的分数
        reel_set: 使用哪一套参数 (1-5)，如果为None则按ReelWeight权重抽取
        drop_set: 使用哪一套掉落参数 (1-5)，如果为None则按DropWeight权重抽取
        """
        self.rows = 7
        self.cols = 7
        self.symbols = symbols if symbols else list(range(2, 9))  # M1-M7 对应编号 2-8
        self.board = np.zeros((self.rows, self.cols), dtype=int)
        self.multipliers = np.ones((self.rows, self.cols), dtype=int)  # 格子倍数，初始为1
        self.score = 0
        self.fixed_cells = set()  # 记录固定位置的格子（Eliminate特色放置的2x2块）
        
        # 选择使用的Reel参数集
        if reel_set is None:
            # 如果没有指定，按照ReelWeight权重抽取
            self.reel_set = self.select_reel_by_weight()
        else:
            self.reel_set = reel_set
        
        # 选择使用的Drop参数集
        if drop_set is None:
            # 如果没有指定，按照DropWeight权重抽取
            self.drop_set = self.select_drop_by_weight()
        else:
            self.drop_set = drop_set
        
        # 加载linkpoint得分表
        if linkpoint is None:
            if GAME_DATA and 'linkpoint' in GAME_DATA:
                self.linkpoint = np.array(GAME_DATA['linkpoint'])
            else:
                # 默认得分表 (7x11)
                self.linkpoint = np.array([
                    [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],  # M1
                    [15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65],  # M2
                    [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70],  # M3
                    [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],  # M4
                    [30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],  # M5
                    [35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85],  # M6
                    [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90],  # M7
                ])
        else:
            self.linkpoint = np.array(linkpoint)
        
        # 加载对应的reel数据和drop数据
        self.load_reel_data()
        self.load_drop_data()
        self.load_eliminate_data()
        
        # 记录消除次数（用于Eliminate特色触发）
        self.eliminate_count = 0
    
    def select_reel_by_weight(self):
        """按照ReelWeight权重选择使用哪一套参数 (1-5)"""
        if GAME_DATA and 'ReelWeight' in GAME_DATA:
            reel_weights = GAME_DATA['ReelWeight']
            # 按权重选择，返回1-5
            idx = self.weighted_choice(reel_weights)
            return idx + 1  # 索引0对应第1套
        else:
            # 如果没有ReelWeight数据，随机选择
            return random.randint(1, 5)
    
    def select_drop_by_weight(self):
        """按照DropWeight权重选择使用哪一套掉落参数 (1-5)"""
        if GAME_DATA and 'DropWeight' in GAME_DATA:
            drop_weights = GAME_DATA['DropWeight']
            # 按权重选择，返回1-5
            idx = self.weighted_choice(drop_weights)
            return idx + 1  # 索引0对应第1套
        else:
            # 如果没有DropWeight数据，随机选择
            return random.randint(1, 5)
    
    def weighted_choice(self, weights):
        """根据权重进行加权随机选择，返回索引"""
        total = sum(weights)
        r = random.uniform(0, total)
        cumulative = 0
        for i, weight in enumerate(weights):
            cumulative += weight
            if r <= cumulative:
                return i
        return len(weights) - 1
    
    def load_reel_data(self):
        """加载对应reel_set的数据"""
        if GAME_DATA:
            reel_key = f'baseGameSymbol{self.reel_set}'
            weight_key = f'baseGameSymbolWeight{self.reel_set}'
            my_key = f'baseGameMY{self.reel_set}'
            
            self.reel_symbols = np.array(GAME_DATA.get(reel_key, []))
            self.reel_weights = np.array(GAME_DATA.get(weight_key, []))
            self.my_weights = np.array(GAME_DATA.get(my_key, []))
        else:
            # 如果没有数据，使用默认值
            self.reel_symbols = None
            self.reel_weights = None
            self.my_weights = None
    
    def load_drop_data(self):
        """加载对应drop_set的掉落数据"""
        if GAME_DATA:
            drop_key = f'BaseGameDrop{self.drop_set}'
            drop_rweight_key = f'BaseGameDropRWeight{self.drop_set}'
            drop_pweight_key = f'BaseGameDropPWeight{self.drop_set}'
            drop_method_key = f'BaseGameDropmethod{self.drop_set}'
            drop_my_key = f'BaseGameDropMy{self.drop_set}'
            
            self.drop_symbol_table = np.array(GAME_DATA.get(drop_key, []))
            self.drop_rweights = np.array(GAME_DATA.get(drop_rweight_key, []))
            self.drop_pweights = np.array(GAME_DATA.get(drop_pweight_key, []))
            self.drop_method_weights = np.array(GAME_DATA.get(drop_method_key, []))
            self.drop_my_weights = np.array(GAME_DATA.get(drop_my_key, []))
        else:
            # 如果没有数据，使用默认值
            self.drop_symbol_table = None
            self.drop_rweights = None
            self.drop_pweights = None
            self.drop_method_weights = None
            self.drop_my_weights = None
    
    def load_eliminate_data(self):
        """加载Eliminate特色数据"""
        if GAME_DATA:
            self.eliminate_trigger = np.array(GAME_DATA.get('Eliminate', []))
            self.eliminate_time = np.array(GAME_DATA.get('EliminateTime', []))
            self.eliminate_symbol = np.array(GAME_DATA.get('EliminateSymbol', []))
        else:
            # 如果没有数据，使用默认值
            self.eliminate_trigger = None
            self.eliminate_time = None
            self.eliminate_symbol = None
    
    def initialize_board(self):
        """初始化游戏版面，使用加权抽取"""
        if self.reel_symbols is None or self.reel_weights is None:
            # 如果没有reel数据，使用原来的随机方式
            for i in range(self.rows):
                for j in range(self.cols):
                    self.board[i][j] = random.choice(self.symbols)
        else:
            # 使用加权抽取
            for row in range(self.rows):
                # 每行独立抽取
                reel_row = self.reel_symbols[row]
                weight_row = self.reel_weights[row]
                
                # 按权重抽取起始位置
                start_idx = self.weighted_choice(weight_row)
                
                # 取7个连续的符号（循环取）
                reel_len = len(reel_row)
                for col in range(self.cols):
                    symbol_value = reel_row[(start_idx + col) % reel_len]
                    # 处理可能的None值或无效数据，统一转换为1
                    if symbol_value is None or symbol_value == '':
                        symbol_id = 1
                    else:
                        try:
                            symbol_id = int(float(symbol_value))  # 先转float再转int，处理小数
                        except (ValueError, TypeError):
                            symbol_id = 1
                    self.board[row][col] = symbol_id
            
            # 转换MY符号
            self.convert_my_symbols()
        
        self.multipliers = np.ones((self.rows, self.cols), dtype=int)
        return self.board
    
    def convert_my_symbols(self):
        """将MY1(9), MY2(10), MY3(11)按权重转换为0~8"""
        if self.my_weights is None or len(self.my_weights) == 0:
            return
        
        for i in range(self.rows):
            for j in range(self.cols):
                symbol = self.board[i][j]
                
                # 如果是MY符号 (9, 10, 11)
                if 9 <= symbol <= 11:
                    my_idx = symbol - 9  # MY1=9对应索引0, MY2=10对应索引1, MY3=11对应索引2
                    
                    if my_idx < len(self.my_weights):
                        # 按照对应的权重转换为0~8
                        weights = self.my_weights[my_idx]
                        new_symbol = self.weighted_choice(weights)
                        self.board[i][j] = new_symbol
    
    def find_connected_symbols(self, row, col, visited):
        """
        使用BFS查找从(row, col)开始的所有相连相同符号
        返回连接的格子坐标列表
        """
        if visited[row][col]:
            return []
        
        symbol = self.board[row][col]
        if symbol == 0:  # 空格子
            return []
        
        connected = []
        queue = deque([(row, col)])
        visited[row][col] = True
        
        while queue:
            r, c = queue.popleft()
            connected.append((r, c))
            
            # 检查四个方向（上下左右）
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.rows and 0 <= nc < self.cols and 
                    not visited[nr][nc] and self.board[nr][nc] == symbol):
                    visited[nr][nc] = True
                    queue.append((nr, nc))
        
        return connected
    
    def find_all_matches(self):
        """
        查找所有需要消除的符号组（5个或以上相连）
        返回：[(符号, 相连数量, 坐标列表), ...]
        """
        visited = np.zeros((self.rows, self.cols), dtype=bool)
        matches = []
        
        for i in range(self.rows):
            for j in range(self.cols):
                if not visited[i][j] and self.board[i][j] != 0:
                    connected = self.find_connected_symbols(i, j, visited)
                    if len(connected) >= 5:  # 5个或以上相连
                        symbol = self.board[i][j]
                        matches.append((symbol, len(connected), connected))
        
        return matches
    
    def calculate_multiplier(self, positions):
        """
        计算消除倍数
        如果所有格子都是x1（没有倍数），则不触发乘倍规则（返回1）
        否则返回所有格子倍数的总和
        """
        multipliers = [self.multipliers[r][c] for r, c in positions]
        
        # 如果所有格子都是1，则不触发乘倍规则
        if all(m == 1 for m in multipliers):
            return 1
        
        # 否则返回所有倍数的总和
        return sum(multipliers)
    
    def get_base_score(self, symbol, count):
        """
        从linkpoint获取基础分数
        symbol: 符号编号 (2-8 对应 M1-M7)
        count: 相连数量 (5-15+)
        """
        symbol_idx = symbol - 2  # M1=2 对应索引0
        count_idx = min(count - 5, 10)  # 5相连对应索引0，15+相连对应索引10
        
        if 0 <= symbol_idx < len(self.linkpoint) and 0 <= count_idx < len(self.linkpoint[0]):
            return self.linkpoint[symbol_idx][count_idx]
        return 0
    
    def upgrade_multipliers(self, positions):
        """
        升级消除格子的倍数
        每次消除后：1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 1024（上限）
        """
        for row, col in positions:
            current = self.multipliers[row][col]
            if current < 1024:
                self.multipliers[row][col] = min(current * 2, 1024)
    
    def remove_symbols_and_score(self, matches):
        """
        消除符号并计算得分
        返回：(消除的总符号数, 本次总得分, 详细信息列表)
        """
        total_removed = 0
        total_score = 0
        details = []
        
        for symbol, count, positions in matches:
            # 计算基础分数
            base_score = self.get_base_score(symbol, count)
            
            # 计算倍数
            multiplier = self.calculate_multiplier(positions)
            
            # 最终得分
            final_score = base_score * multiplier
            
            # 升级格子倍数
            self.upgrade_multipliers(positions)
            
            # 消除符号
            for row, col in positions:
                self.board[row][col] = 0
            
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
    
    def drop_symbols(self):
        """让符号向下掉落填补空位，倍数也跟随掉落，固定格子保持不变"""
        for col in range(self.cols):
            # 从下往上收集非固定的非空符号和对应的倍数
            non_empty_symbols = []
            non_empty_multipliers = []
            
            for row in range(self.rows - 1, -1, -1):
                if (row, col) not in self.fixed_cells and self.board[row][col] != 0:
                    non_empty_symbols.append(self.board[row][col])
                    non_empty_multipliers.append(self.multipliers[row][col])
            
            # 从下往上填充（跳过固定格子）
            for row in range(self.rows - 1, -1, -1):
                if (row, col) in self.fixed_cells:
                    # 固定格子保持不变
                    continue
                elif non_empty_symbols:
                    self.board[row][col] = non_empty_symbols.pop(0)
                    self.multipliers[row][col] = non_empty_multipliers.pop(0)
                else:
                    self.board[row][col] = 0
                    self.multipliers[row][col] = 1  # 新格子倍数重置为1
    
    def fill_empty_spaces(self):
        """用新符号填充空位，新格子倍数为1，使用掉落参数，跳过固定格子"""
        if self.drop_symbol_table is None or self.drop_method_weights is None:
            # 如果没有掉落数据，使用原来的随机方式
            for i in range(self.rows):
                for j in range(self.cols):
                    if self.board[i][j] == 0 and (i, j) not in self.fixed_cells:
                        self.board[i][j] = random.choice(self.symbols)
                        self.multipliers[i][j] = 1
        else:
            # 先决定使用哪种掉落方法
            drop_method = self.weighted_choice(self.drop_method_weights)
            
            if drop_method == 0:
                # 方法1: 按照BaseGameDropRWeight每行独立抽取
                for row in range(self.rows):
                    for col in range(self.cols):
                        if self.board[row][col] == 0 and (row, col) not in self.fixed_cells:
                            drop_row = self.drop_symbol_table[row]
                            drop_weight_row = self.drop_rweights[row]
                            
                            # 按权重抽取一个符号
                            idx = self.weighted_choice(drop_weight_row)
                            symbol_value = drop_row[idx]
                            
                            # 处理可能的None值
                            if symbol_value is None or symbol_value == '':
                                symbol_id = 1
                            else:
                                try:
                                    symbol_id = int(float(symbol_value))
                                except (ValueError, TypeError):
                                    symbol_id = 1
                            
                            self.board[row][col] = symbol_id
                            self.multipliers[row][col] = 1
            else:
                # 方法2: 按照BaseGameDropPWeight单次抽取位置，所有行使用相同位置
                # 抽取一个位置索引
                position_idx = self.weighted_choice(self.drop_pweights)
                
                for row in range(self.rows):
                    for col in range(self.cols):
                        if self.board[row][col] == 0 and (row, col) not in self.fixed_cells:
                            drop_row = self.drop_symbol_table[row]
                            
                            # 所有行都使用相同的position_idx
                            symbol_value = drop_row[position_idx % len(drop_row)]
                            
                            # 处理可能的None值
                            if symbol_value is None or symbol_value == '':
                                symbol_id = 1
                            else:
                                try:
                                    symbol_id = int(float(symbol_value))
                                except (ValueError, TypeError):
                                    symbol_id = 1
                            
                            self.board[row][col] = symbol_id
                            self.multipliers[row][col] = 1
            
            # 转换MY符号（使用drop的MY权重）
            self.convert_drop_my_symbols()
            
            # 检查并修正每行的C1数量（每行最多1个C1）
            self.fix_c1_limit()
    
    def fix_c1_limit(self):
        """确保每行最多只有1个C1（符号1），多余的C1替换为MY1（符号9）"""
        for row in range(self.rows):
            c1_positions = []
            # 找出该行所有的C1位置
            for col in range(self.cols):
                if self.board[row][col] == 1:
                    c1_positions.append(col)
            
            # 如果有多个C1，保留第一个，其余替换为MY1
            if len(c1_positions) > 1:
                for col in c1_positions[1:]:
                    self.board[row][col] = 9  # MY1
    
    def convert_drop_my_symbols(self):
        """将掉落的MY1(9), MY2(10), MY3(11)按BaseGameDropMy权重转换为0~8"""
        if self.drop_my_weights is None or len(self.drop_my_weights) == 0:
            return
        
        for i in range(self.rows):
            for j in range(self.cols):
                symbol = self.board[i][j]
                
                # 如果是MY符号 (9, 10, 11)
                if 9 <= symbol <= 11:
                    my_idx = symbol - 9  # MY1=9对应索引0, MY2=10对应索引1, MY3=11对应索引2
                    
                    if my_idx < len(self.drop_my_weights):
                        # 按照对应的权重转换为0~8
                        weights = self.drop_my_weights[my_idx]
                        new_symbol = self.weighted_choice(weights)
                        self.board[i][j] = new_symbol
    
    def process_cascades(self):
        """
        处理连锁消除，直到没有可消除的符号
        返回：(连锁次数, 总消除符号数, 总得分, 所有详细信息)
        """
        cascade_count = 0
        total_removed = 0
        total_score = 0
        all_details = []
        
        while True:
            # 查找匹配
            matches = self.find_all_matches()
            if not matches:
                # 没有可消除的符号，尝试触发Eliminate特色
                if self.try_eliminate_feature():
                    # 特色触发成功，继续循环检查是否有新的消除
                    continue
                else:
                    # 特色未触发或没有特色数据，结束循环
                    break
            
            # 消除符号并计算得分
            removed, score, details = self.remove_symbols_and_score(matches)
            total_removed += removed
            total_score += score
            cascade_count += 1
            self.eliminate_count += 1  # 每次cascade增加1次消除计数（不管有多少个match）
            
            all_details.append({
                'cascade': cascade_count,
                'matches': details
            })
            
            # 符号掉落
            self.drop_symbols()
            
            # 填充新符号
            self.fill_empty_spaces()
        
        return cascade_count, total_removed, total_score, all_details
    
    def play_round(self):
        """
        执行一轮游戏（通常是玩家交换符号后触发）
        返回：(连锁次数, 总消除数, 总得分, 详细信息)
        """
        # 重置消除计数和固定格子
        self.eliminate_count = 0
        self.fixed_cells.clear()
        
        cascade_count, total_removed, round_score, details = self.process_cascades()
        self.score += round_score
        
        return cascade_count, total_removed, round_score, details
    
    def try_eliminate_feature(self):
        """
        尝试触发Eliminate特色
        根据当前消除次数决定触发概率
        返回：是否触发成功
        """
        if self.eliminate_trigger is None or self.eliminate_time is None or self.eliminate_symbol is None:
            return False
        
        # 根据消除次数确定使用哪组权重
        if self.eliminate_count == 0:
            trigger_idx = 0
        elif 1 <= self.eliminate_count <= 3:
            trigger_idx = 1
        elif 4 <= self.eliminate_count <= 6:
            trigger_idx = 2
        elif 7 <= self.eliminate_count <= 9:
            trigger_idx = 3
        else:  # 10+
            trigger_idx = 4
        
        # 获取触发权重和不触发权重
        if trigger_idx >= len(self.eliminate_trigger):
            return False
        
        trigger_weight = self.eliminate_trigger[trigger_idx][0]  # 触发权重
        no_trigger_weight = self.eliminate_trigger[trigger_idx][1]  # 不触发权重
        
        # 按权重决定是否触发
        weights = [trigger_weight, no_trigger_weight]
        if self.weighted_choice(weights) != 0:
            # 未触发
            return False
        
        # 触发特色，决定放置多少个2x2块
        num_blocks = self.weighted_choice(self.eliminate_time) + 1  # 索引0对应1个块
        
        # 放置2x2块，确保不重叠
        placed_blocks = 0
        max_attempts = 100  # 最多尝试100次
        attempts = 0
        occupied_cells = set(self.fixed_cells)  # 从已有的固定格子开始（包括之前残留的2x2块）
        
        while placed_blocks < num_blocks and attempts < max_attempts:
            attempts += 1
            
            # 随机选择一个2x2的起始位置（确保不会超出边界）
            start_row = random.randint(0, self.rows - 2)
            start_col = random.randint(0, self.cols - 2)
            
            # 检查这个2x2区域是否与已放置的块重叠，或者包含C1符号
            block_cells = [(start_row + dr, start_col + dc) for dr in range(2) for dc in range(2)]
            if any(cell in occupied_cells for cell in block_cells):
                # 有重叠，跳过这次尝试
                continue
            
            # 检查是否有C1符号（符号1）
            has_c1 = any(self.board[r][c] == 1 for r, c in block_cells)
            if has_c1:
                # 有C1符号，跳过这次尝试
                continue
            
            # 选择要替换成的符号
            symbol_id = self.weighted_choice(self.eliminate_symbol)
            
            # 如果是第一个2x2块，必须至少和一个与自身相同的symbol相连
            if placed_blocks == 0:
                # 检查2x2块周围的8个位置是否有相同符号（不包括四个角）
                # 2x2块占据 (start_row, start_col) 到 (start_row+1, start_col+1)
                adjacent_positions = [
                    # 上方2个
                    (start_row - 1, start_col), (start_row - 1, start_col + 1),
                    # 下方2个
                    (start_row + 2, start_col), (start_row + 2, start_col + 1),
                    # 左边2个
                    (start_row, start_col - 1), (start_row + 1, start_col - 1),
                    # 右边2个
                    (start_row, start_col + 2), (start_row + 1, start_col + 2)
                ]
                
                has_adjacent = False
                for nr, nc in adjacent_positions:
                    if (0 <= nr < self.rows and 0 <= nc < self.cols and 
                        self.board[nr][nc] == symbol_id):
                        has_adjacent = True
                        break
                
                if not has_adjacent:
                    # 第一个块没有相邻的相同符号，跳过这次尝试
                    continue
            
            # 替换2x2区域，并标记为固定格子
            for dr in range(2):
                for dc in range(2):
                    r, c = start_row + dr, start_col + dc
                    self.board[r][c] = symbol_id
                    occupied_cells.add((r, c))
                    self.fixed_cells.add((r, c))  # 标记为固定格子
            
            placed_blocks += 1
        
        return placed_blocks > 0
    
    def print_board(self):
        """打印当前版面和倍数"""
        print("\n当前版面：")
        for i, row in enumerate(self.board):
            print(" ".join([f"M{s-1}" if s > 0 else " 0" for s in row]))
        
        print("\n格子倍数：")
        for i, row in enumerate(self.multipliers):
            print(" ".join([f"x{m:4d}" for m in row]))
        
        print(f"\n当前总分: {self.score}\n")

def basegame(rounds):
    """
    运行指定次数的基础游戏
    rounds: 游戏轮数
    返回: (每轮的分数列表, 每轮结束时的C1数量列表)
    """
    scores = []
    c1_counts = []
    
    for i in range(rounds):
        # 创建新游戏实例
        game = Game7x7()
        
        # 初始化版面
        game.initialize_board()
        
        # 执行一轮游戏
        cascade, removed, score, details = game.play_round()
        
        # 记录分数
        scores.append(score)
        
        # 统计结束时的C1数量
        c1_count = np.sum(game.board == 1)
        c1_counts.append(c1_count)
    
    return scores, c1_counts



# %%