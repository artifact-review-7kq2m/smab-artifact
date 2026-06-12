"""
训练监控和收敛判断模块

判断训练是否已经充分，可以停止训练
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import deque


class TrainingMonitor:
    """训练收敛监控器"""
    
    def __init__(
        self,
        window_size: int = 5,  # 滑动窗口大小（period数）
        convergence_threshold: float = 0.02,  # 收敛阈值（2%变化）
        min_periods: int = 5,  # 最少训练period数
        max_periods: int = 30  # 最多训练period数
    ):
        """
        初始化训练监控器
        
        Args:
            window_size: 用于计算趋势的滑动窗口大小
            convergence_threshold: 认为收敛的阈值（相对变化率）
            min_periods: 最少需要训练的period数
            max_periods: 最多训练的period数
        """
        self.window_size = window_size
        self.convergence_threshold = convergence_threshold
        self.min_periods = min_periods
        self.max_periods = max_periods
        
        # 记录每个period的指标
        self.period_metrics = []
        
    def record_period(self, period_idx: int, metrics: Dict):
        """
        记录一个period的训练指标
        
        Args:
            period_idx: period索引
            metrics: 指标字典，应包含：
                - total_P: 该period的总社会福利
                - total_R: 该period的总平台收入
                - avg_alpha: 平均温度调整参数
                - avg_beta: 平均出价调整参数
                - avg_gamma: 平均bar调整参数
        """
        self.period_metrics.append({
            'period': period_idx,
            **metrics
        })
    
    def check_convergence(self) -> Tuple[bool, Dict[str, any]]:
        """
        检查训练是否已经收敛
        
        Returns:
            (is_converged, diagnostics)
            - is_converged: 是否收敛
            - diagnostics: 诊断信息字典
        """
        n_periods = len(self.period_metrics)
        
        # 诊断信息
        diagnostics = {
            'n_periods': n_periods,
            'min_periods_met': n_periods >= self.min_periods,
            'max_periods_reached': n_periods >= self.max_periods,
            'checks': {}
        }
        
        # 检查1: 最少period数
        if n_periods < self.min_periods:
            diagnostics['reason'] = f'训练不足，需要至少{self.min_periods}个period，当前{n_periods}个'
            diagnostics['recommendation'] = f'继续训练至少{self.min_periods - n_periods}个period'
            return False, diagnostics
        
        # 检查2: 最大period数
        if n_periods >= self.max_periods:
            diagnostics['reason'] = f'达到最大训练period数({self.max_periods})'
            diagnostics['recommendation'] = '可以停止训练并测试'
            return True, diagnostics
        
        # 检查3: 性能指标稳定性（需要足够的窗口）
        if n_periods < self.window_size + 2:
            diagnostics['reason'] = f'数据不足以判断趋势，需要至少{self.window_size + 2}个period'
            diagnostics['recommendation'] = f'继续训练{self.window_size + 2 - n_periods}个period'
            return False, diagnostics
        
        # 计算最近窗口的指标趋势
        recent_metrics = self.period_metrics[-self.window_size:]
        
        # 检查社会福利(P)的稳定性
        p_values = [m['total_P'] for m in recent_metrics]
        p_stability = self._check_stability(p_values, 'Social Welfare (P)')
        diagnostics['checks']['P_stability'] = p_stability
        
        # 检查平台收入(R)的稳定性
        r_values = [m['total_R'] for m in recent_metrics]
        r_stability = self._check_stability(r_values, 'Platform Revenue (R)')
        diagnostics['checks']['R_stability'] = r_stability
        
        # 检查决策参数的稳定性
        alpha_values = [m.get('avg_alpha', 0) for m in recent_metrics]
        alpha_stability = self._check_stability(alpha_values, 'Alpha (temperature)')
        diagnostics['checks']['alpha_stability'] = alpha_stability
        
        beta_values = [m.get('avg_beta', 0) for m in recent_metrics]
        beta_stability = self._check_stability(beta_values, 'Beta (bidding)')
        diagnostics['checks']['beta_stability'] = beta_stability
        
        gamma_values = [m.get('avg_gamma', 0) for m in recent_metrics]
        gamma_stability = self._check_stability(gamma_values, 'Gamma (bar)')
        diagnostics['checks']['gamma_stability'] = gamma_stability
        
        # 综合判断
        stability_scores = [
            p_stability['is_stable'],
            r_stability['is_stable'],
            alpha_stability['is_stable'],
            beta_stability['is_stable'],
            gamma_stability['is_stable']
        ]
        
        stable_count = sum(stability_scores)
        total_checks = len(stability_scores)
        
        diagnostics['stability_ratio'] = f'{stable_count}/{total_checks}'
        
        # 至少80%的指标稳定才认为收敛
        is_converged = stable_count >= total_checks * 0.8
        
        if is_converged:
            diagnostics['reason'] = f'训练收敛：{stable_count}/{total_checks}个指标稳定'
            diagnostics['recommendation'] = '可以停止训练并测试效果'
        else:
            diagnostics['reason'] = f'训练未收敛：仅{stable_count}/{total_checks}个指标稳定'
            diagnostics['recommendation'] = '建议继续训练2-3个period'
            
            # 列出不稳定的指标
            unstable_metrics = []
            if not p_stability['is_stable']:
                unstable_metrics.append(f"P (变化率: {p_stability['change_rate']:.1%})")
            if not r_stability['is_stable']:
                unstable_metrics.append(f"R (变化率: {r_stability['change_rate']:.1%})")
            if not alpha_stability['is_stable']:
                unstable_metrics.append(f"Alpha (变化率: {alpha_stability['change_rate']:.1%})")
            if not beta_stability['is_stable']:
                unstable_metrics.append(f"Beta (变化率: {beta_stability['change_rate']:.1%})")
            if not gamma_stability['is_stable']:
                unstable_metrics.append(f"Gamma (变化率: {gamma_stability['change_rate']:.1%})")
            
            diagnostics['unstable_metrics'] = unstable_metrics
        
        return is_converged, diagnostics
    
    def _check_stability(self, values: List[float], metric_name: str) -> Dict:
        """
        检查指标序列的稳定性
        
        Args:
            values: 指标值序列
            metric_name: 指标名称
            
        Returns:
            稳定性诊断字典
        """
        if len(values) < 2:
            return {
                'is_stable': False,
                'reason': 'insufficient data',
                'metric': metric_name
            }
        
        # 计算均值和标准差
        mean_val = np.mean(values)
        std_val = np.std(values)
        
        # 计算变化率（最大值与最小值的相对差异）
        if mean_val != 0:
            change_rate = (max(values) - min(values)) / abs(mean_val)
        else:
            change_rate = float('inf')
        
        # 计算趋势（线性回归斜率）
        x = np.arange(len(values))
        if len(values) > 1:
            slope = np.polyfit(x, values, 1)[0]
            trend_rate = abs(slope / mean_val) if mean_val != 0 else float('inf')
        else:
            trend_rate = 0
        
        # 判断稳定性
        is_stable = change_rate < self.convergence_threshold
        
        return {
            'is_stable': is_stable,
            'metric': metric_name,
            'mean': mean_val,
            'std': std_val,
            'change_rate': change_rate,
            'trend_rate': trend_rate,
            'threshold': self.convergence_threshold,
            'values': values
        }
    
    def get_training_summary(self) -> Dict:
        """获取训练摘要"""
        if not self.period_metrics:
            return {'status': 'no data'}
        
        n_periods = len(self.period_metrics)
        
        # 计算总体趋势
        all_p = [m['total_P'] for m in self.period_metrics]
        all_r = [m['total_R'] for m in self.period_metrics]
        
        return {
            'n_periods': n_periods,
            'total_P_trend': all_p,
            'total_R_trend': all_r,
            'latest_P': all_p[-1] if all_p else 0,
            'latest_R': all_r[-1] if all_r else 0,
            'avg_P': np.mean(all_p),
            'avg_R': np.mean(all_r),
            'P_improvement': (all_p[-1] - all_p[0]) / all_p[0] if all_p[0] != 0 else 0,
            'R_improvement': (all_r[-1] - all_r[0]) / all_r[0] if all_r[0] != 0 else 0
        }
    
    def print_convergence_report(self):
        """打印收敛诊断报告"""
        is_converged, diagnostics = self.check_convergence()
        
        print("\n" + "="*70)
        print("训练收敛诊断报告")
        print("="*70)
        
        print(f"\n当前训练进度: {diagnostics['n_periods']} periods")
        print(f"最少需要: {self.min_periods} periods")
        print(f"最多训练: {self.max_periods} periods")
        
        print(f"\n收敛状态: {'✅ 已收敛' if is_converged else '⏳ 未收敛'}")
        print(f"原因: {diagnostics['reason']}")
        print(f"建议: {diagnostics['recommendation']}")
        
        if 'checks' in diagnostics and diagnostics['checks']:
            print(f"\n稳定性检查 ({diagnostics.get('stability_ratio', 'N/A')}):")
            for check_name, check_result in diagnostics['checks'].items():
                status = "✓" if check_result['is_stable'] else "✗"
                metric = check_result['metric']
                change = check_result['change_rate']
                print(f"  [{status}] {metric}: 变化率 {change:.1%} (阈值: {self.convergence_threshold:.1%})")
        
        if 'unstable_metrics' in diagnostics:
            print(f"\n不稳定的指标:")
            for metric in diagnostics['unstable_metrics']:
                print(f"  • {metric}")
        
        # 打印训练摘要
        summary = self.get_training_summary()
        if summary.get('n_periods', 0) > 0:
            print(f"\n训练摘要:")
            print(f"  总period数: {summary['n_periods']}")
            print(f"  最新 P: {summary['latest_P']:.2f}")
            print(f"  最新 R: {summary['latest_R']:.2f}")
            print(f"  平均 P: {summary['avg_P']:.2f}")
            print(f"  平均 R: {summary['avg_R']:.2f}")
            print(f"  P 改善: {summary['P_improvement']:.1%}")
            print(f"  R 改善: {summary['R_improvement']:.1%}")
        
        print("="*70 + "\n")
        
        return is_converged, diagnostics


def analyze_training_history(history: List[Dict], window_size: int = 5) -> Dict:
    """
    分析训练历史，提取period级别的指标
    
    Args:
        history: 训练历史（timestep级别）
        window_size: 滑动窗口大小
        
    Returns:
        period级别的指标字典
    """
    # 按period分组
    from collections import defaultdict
    period_data = defaultdict(list)
    
    for record in history:
        period_idx = record.get('period', 0)
        period_data[period_idx].append(record)
    
    # 计算每个period的聚合指标
    period_metrics = []
    for period_idx in sorted(period_data.keys()):
        records = period_data[period_idx]
        
        # 该period的总P和R (兼容不同字段名)
        total_P = sum(r.get('P', r.get('social_welfare', 0)) for r in records)
        total_R = sum(r.get('R', r.get('platform_revenue', 0)) for r in records)
        
        # 平均决策参数
        avg_alpha = np.mean([r.get('alpha_t', 0) for r in records])
        
        # beta和gamma是字典，需要特殊处理
        all_beta = []
        all_gamma = []
        for r in records:
            beta = r.get('beta_t', {})
            gamma = r.get('gamma_t', {})
            if isinstance(beta, dict):
                all_beta.extend(beta.values())
            if isinstance(gamma, dict):
                all_gamma.extend(gamma.values())
        
        avg_beta = np.mean(all_beta) if all_beta else 0
        avg_gamma = np.mean(all_gamma) if all_gamma else 0
        
        period_metrics.append({
            'period': period_idx,
            'total_P': total_P,
            'total_R': total_R,
            'avg_alpha': avg_alpha,
            'avg_beta': avg_beta,
            'avg_gamma': avg_gamma,
            'n_timesteps': len(records)
        })
    
    return period_metrics
