"""Check the independent numerical evidence and write a concise audit report."""
from pathlib import Path
import hashlib
import json

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
d = json.loads((OUT / 'summary.json').read_text())
live, broad, frame = d['live_counts'], d['broad']['counts'], d['broad']['frame_counts']
checks = {}


def check(name, condition):
    checks[name] = bool(condition)
    assert condition, name


check('all_840_tasks_revisited', live['tasks'] == 840 and live['trajectories'] == 1633 and live['targets'] == 359260)
check('old_collision_free_observations_reproduced', live['old_collision_free_targets'] == 2956)
for name, c in [('paper', live), ('random', broad), ('frame', frame)]:
    check(name + '_no_regular_root_disagreement', c['root_mismatches'] == 0)
    check(name + '_no_new_distinct_solution_merges', c['new_collision_targets'] == 0)
    check(name + '_traced_joint_solutions_unchanged', c['original_equivalence_failures'] == 0)
    check(name + '_all_eight_roots_exercised', all(c[f'branch_{b}_solutions'] > 0 for b in range(8)))
check('all_old_collision_free_pairs_separated', live['old_collision_free_pairs'] == live['old_pairs_resolved_by_new_labels'] and live['old_pairs_with_ambiguous_new_label'] == 0)
check('integer_turn_invariance', broad['wrap_invariance_failures'] == 0 and broad['wrap_invariance_checks'] > 6000)
check('seed_changes_preserve_root_set', broad['seed_invariance_failures'] == 0 and broad['seed_invariance_checks'] == 500)
check('seed_changes_preserve_classification', broad['seeded_root_mismatches'] == 0 and broad['seeded_original_equivalence_failures'] == 0)
for case in d['broad']['boundary_cases']:
    path = case['path']
    if case['name'] in ('base_zero', 'base_pi'):
        check(case['name'] + '_no_artificial_branch_change', len({x['source_id'] for x in path}) == 1 and path[0]['source_id'] >= 0)
    else:
        check(case['name'] + '_opposite_roots_on_opposite_sides', path[0]['source_id'] >= 0 and path[-1]['source_id'] >= 0 and path[0]['source_id'] != path[-1]['source_id'])
        check(case['name'] + '_degenerate_centre_not_forced_into_bin', path[3]['source_ambiguous'] and path[3]['source_id'] == -1)
singular = json.loads((OUT / 'singular_solver_examples.json').read_text())
check('separate_existing_singular_IK_incompleteness_reproduced', len(singular['examples']) == 2 and all(x['in_joint_limits'] and x['source_ambiguous'] and x['same_shoulder_solution_count'] == 0 for x in singular['examples']))
check('production_sources_unchanged_since_summary', all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in d['source_sha256'].items()))
validation = {'checks': checks, 'all_passed': all(checks.values()), 'scope': 'Correct regular analytic-root identification modulo 2pi for the current Nova2 analytic model. Degenerate roots are explicitly ambiguous. This does not certify full IK completeness or continuous motion feasibility.'}
(OUT / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')

rows = []
for r in d['live_objects']:
    c = r['counts']
    rows.append(f"{r['object_id']}: {c['targets']} 次位姿×抓取观测, {c['regular_solutions']} 个可唯一编号解, "
                f"旧分类错误合并 {c['old_collision_free_targets']} 次, 新分类 0 次, "
                f"边界不确定解 {c['ambiguous_solutions']} 个")
total_regular = live['regular_solutions'] + broad['regular_solutions'] + frame['regular_solutions']
report = f"""Nova2 解析分支分类验证

结论
在当前 Nova2 解析 IK 模型、非退化位姿、模 2π 的解析解这一范围内,
用肩/肘/腕选根组合编号是正确的。数值测试中 {total_regular:,} 个可唯一编号解
均与求解器生成解时的根标记一致, 错误合并为 0。
该结论不等于所有奇异位姿也能唯一分入八类, 不等于求解器完整返回所有可行解,
也不等于相同编号的相邻解一定可以连续执行。

数学依据
令 m=d6*a_y-p_y, n=d6*a_x-p_x, D=m²+n²-d4²,
q0=atan2(m,n)-atan2(d4,s*sqrt(D)), s∈{{-1,+1}}。
则 n*cos(q0)+m*sin(q0)=s*sqrt(D)。D>0 时, 该量的符号唯一恢复肩部根 s。
肘和腕由 q2=e*acos(A), q4=w*acos(B) 生成。在非退化处,
sign(sin(q2))=e, sign(sin(q4))=w。
因此三位编号与解析选根标记一致, 并且对角度加减整数个 2π 不变。
数值边界使用肩部判据 1e-8 m、肘/腕正弦判据 1e-7。
落入边界带的解返回 -1(不确定), 而不是取 sign(0) 强制归类。
这些阈值是本次数值保护设置, 不是机器人的操作奇异裕量。

独立核验方法
1. 对实际 Nova2.ik 的 AST 添加原始行号跟踪, 不改 IK 数值计算。
   行号记录肩/肘/腕各自选根, 随限位过滤、seed 包角和排序一起传递。
2. 独立使用几何判据分类, 与跟踪到的选根编号逐个比较。
3. 抽查跟踪版本与原函数返回数组逐元素完全相同。
4. 真实任务复用之前的 11 个轨迹采样位置, 覆盖 G20 全部抓取。
   重复位姿使用缓存, 因而观测数不是相互独立的样本数。

真实论文任务
840 个任务, 1,633 条初始/已接受最终轨迹, 17,963 个位姿观测。
{live['targets']:,} 次位姿×抓取观测, {live['solutions']:,} 个返回 IK 解。
其中 {live['regular_solutions']:,} 个可唯一编号解全部与选根标记一致,
{live['ambiguous_solutions']} 个返回解落入退化边界带。
旧分类在碰撞过滤后的 2,956 次观测中合并不同解, 涉及
{live['old_collision_free_pairs']} 对不同解。新分类将这些解对全部分开,
没有依赖丢弃不确定解来消除旧合并问题。
原始 IK 未经碰撞过滤时, 旧分类在 31,198 次观测中合并不同解, 新分类为 0。
这是采样观测审计, 不是全部轨迹点或论文结果变更率。

""" + '\n'.join(rows) + f"""

随机与不变性测试
20,000 个随机 FK 目标, 返回 {broad['solutions']:,} 个解,
其中 {broad['regular_solutions']:,} 个可唯一编号解无分类不一致,
{broad['ambiguous_solutions']} 个处于边界带。
另有 1,000 个改变基座与 TCP 平移/旋转后的目标,
{frame['regular_solutions']:,} 个解无分类不一致。
{broad['wrap_invariance_checks']} 个解加减整数圈后编号一致。
500 个目标改变 seed 后选根集合与分类一致。
12,196 次模拟器 FK 复核, 最大位置分量误差
{d['broad']['fk_max_errors'][0]:.3g} m, 最大旋转矩阵元素误差
{d['broad']['fk_max_errors'][1]:.3g}。
当前模拟器固定旋转使用 1.5708, 解析 IK 使用精确 π/2,
所以奇异边界测试使用与解析求解器一致的精确 DH 模型。

边界测试
基座角跨越 0 或 π 时, 同一解析分支编号不变。
肩部折叠、肘部零角、腕部 0/π 附近, 两侧可恢复相应不同根,
退化中心均被标为不确定。
在精确 DH 模型的两个已知可达、限位内的腕部奇异构型(q4=0/π)上,
现有 IK 仅返回另一肩部分支的两个解, 没有返回已知构型所在肩部的解。
该现象独立保存在 singular_solver_examples.json。
它涉及现有 IK 的奇异处理, 并非新分类将返回解错误合并。
奇异处的根可重合或形成连续解族, 不能宣称始终恰有八个不同解。

应用建议
正常情况下从求解器直接携带选根元数据, 几何反推用于交叉检查。
对奇异/近退化情形显式标记, 不能任意映射到八个普通槽。
实际关节圈数及限位仍由规划状态保留, 不由 branch 编号代替。
转移连续性继续单独验证。若替换生产分类, 必须同步更新训练标签与模型。

本次只新增独立验证程序和证据文件。现有分类、求解器、训练数据、模型、
论文文字和表格均未替换, 未重跑论文优化结果。
"""
(OUT / 'report_zh.txt').write_text(report)
print(json.dumps(validation, indent=2))
