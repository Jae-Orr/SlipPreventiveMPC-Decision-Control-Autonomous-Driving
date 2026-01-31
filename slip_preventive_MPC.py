#!/usr/bin/env python3
# ============================================================================
# [변경] ROS 연동 추가
# - 기존: 순수 Python 스크립트 (standalone)
# - 변경: ROS 노드로 동작, 모라이 시뮬레이터와 연동
# ============================================================================
import rospy                                    # [추가] ROS Python 클라이언트
import casadi as ca
import numpy as np
import math                                     # [추가] 삼각함수, 각도 변환용
from dataclasses import dataclass
from scipy.spatial import KDTree
from morai_msgs.msg import EgoVehicleStatus     # [추가] 모라이 Ego 차량 상태 메시지
from morai_msgs.msg import CtrlCmd              # [추가] 모라이 제어 명령 메시지
from morai_msgs.msg import ObjectStatusList     # [추가] /Object_topic 메시지 타입
from std_msgs.msg import Float64MultiArray      # [추가] 제어 명령 발행용
from nav_msgs.msg import Path                   # [추가] RViz 경로 시각화용
from geometry_msgs.msg import PoseStamped       # [추가] RViz 경로 시각화용
from geometry_msgs.msg import TransformStamped  # [추가] tf broadcast용
from visualization_msgs.msg import Marker       # [추가] RViz 화살표 시각화용
import tf2_ros                                  # [추가] tf broadcaster용

# 데이터 로깅 여부
ENABLE_DATA_LOGGING = True  # True: 텍스트 파일에 데이터 저장, False: 저장 안 함
log_filename = "/home/yhj/catkin_ws/src/nmpc_controller/scripts/nstp_output_2.txt"

# MPC 변수
N        = 40               # Horizon
DT       = 0.1              # Time step [s]
MAX_OBS  = 5                # 최대 장애물 수

# 제약 상수
A_MIN = -10.0                # 가속도 하한 [m/s^2]
A_MAX =  10.0                # 가속도 상한 [m/s^2]
V_MIN =  3.0                 # 속도 하한 [m/s]
V_MAX =  12.0                # 속도 상한 [m/s]

# 차량 제원 : 아이오닉5
vehicle_wb          = 3.0                   # 휠베이스 [m]
vehicle_width       = 1.892                 # 차량 너비 [m]
vehicle_length      = 4.635                 # 차량 전체 길이 [m]
vehicle_height      = 1.605                 # 차량 높이 [m]
vehicle_lf          = 1.5                   # 무게중심~앞바퀴 거리 [m]
vehicle_lr          = 1.5                   # 무게중심~뒷바퀴 거리 [m]
vehicle_h_cg_z      = 0.609                 # 무게중심 높이 [m]
vehicle_m           = 2065                  # 차량 질량 [kg]
vehicle_t_track     = 1.55                  # 트랙폭 : 좌우 타이어 중심 간 거리 [m]
STEER_MAX           = np.deg2rad(35)        # 최대 조향각 [rad]
STEER_RATE_MAX      = np.deg2rad(15) / DT   # 최대 조향각 레이트 [rad/s]

# 기타 변수
mu_long = 1.0               # 종방향 마찰계수
mu_lat  = 0.9               # 횡방향 마찰계수
gravity = 9.81              # 중력 가속도 [m/s^2]

# 비용 가중치
eps         = 1e-6
w_d         = 55.0        # 경로 이탈 가중치 (장애물 회피 우선, 미리 회피 가능하도록 낮춤)
w_dpsi      = 35.0        # 헤딩 오차 가중치 (방향 정렬)
w_acc       = 0.05        # 가속도 크기
w_del       = 10.0        # 조향각 가중치
w_goal      = 10.8        # 목표 s 진행 (전진 욕구 강화)
w_v         = 0.01        # 목표속도 추종 가중치 (직선에서 속도 유지)

w_deldot  = 12.0        # 급격한 조향 변화 억제 (부드러운 주행)
w_jerk    = 1.0         # 급격한 가속도 변화 억제
v_target  = 9.5         # 목표 속도 [m/s]

w_lambda  = 3000.0      # 타이어 한계 최적화 (곡률 큰 경로에서 속도 낮추도록 증가)
# w_lambda  = 0           # 타이어 한계 최적화 OFF

R_safe       = 4.0              # 실제로 피해야 할 반경
R_infl       = R_safe + 3.8     # 영향 시작 거리 (더 멀리서 회피 시작)
w_obs_near   = 200.0            # 영향권 회피 (미리 회피하도록 증가)
w_obs_inside = 220.0            # 안전 반경 침범 시 강력 가중치    


@dataclass
class Obstacle:
    x: float; y: float      # 시작 위치
    vx: float; vy: float    # 속도 [m/s]
    label: str = "car"      # label (우선도 결정용)

class NSTP:
    # --------------------
    def __init__(self, ref_path_xy):
        self.ref_xy = np.asarray(ref_path_xy, float)
        self._prep_ref_path()
        self._build_symbolic_problem()      # 그래프 + JIT 1회

        # warm start
        self.sol = None

    # --------------------
    def _prep_ref_path(self):
        diff = np.diff(self.ref_xy, axis=0)
        seg_len      = np.linalg.norm(diff, axis=1)
        self.ref_s   = np.hstack(([0.], np.cumsum(seg_len)))
        self.seg_u   = np.vstack([diff/seg_len[:,None], diff[-1]/seg_len[-1]])
        self.seg_n   = np.column_stack([-self.seg_u[:,1], self.seg_u[:,0]])
        self.kdtree  = KDTree(self.ref_xy)
        self.s_goal  = float(self.ref_s[-1])   # [기본] 전체 경로 끝점


    # --------------------
    def _cart2frenet(self, xy):
        idx_v = self.kdtree.query(xy)[1]                    # 가장 가까운 점 인덱스
        s_out, d_out = [], []
        for p, iv in zip(xy, idx_v):    
            cand = [max(iv-1,0), iv]                        # 가장 가까운 세그먼트 후보 (인덱스 기준 이전/이후 세그먼트)
            best = (1e9,None,None)                          # (거리제곱, s, d)
            for seg in cand:
                p0, p1  = self.ref_xy[seg:seg+2]            # 세그먼트 양 끝점
                v       = p1-p0                             # 세그먼트 방향벡터
                L2      = v.dot(v)                          # 세그먼트 길이 제곱
                t       = np.clip((p-p0).dot(v)/L2, 0, 1)   # 세그먼트 상의 실제 좌표 투영비율 (0~1)
                proj    = p0 + t*v                          # 세그먼트 상의 실제 좌표 투영점
                d_vec   = p - proj                          # d방향 벡터
                d_val   = np.linalg.norm(d_vec)             # 실제 좌표 d 크기
                if np.cross(v, d_vec) < 0: d_val*=-1        # 외적 이용하여 실제 좌표 d 부호 결정
                if d_val**2 < best[0]:                      # 최소거리 갱신    
                    best = (d_val**2, self.ref_s[seg]+t*np.linalg.norm(v), d_val)
            s_out.append(best[1]); d_out.append(best[2])
        return np.c_[s_out, d_out]
    
    # --------------------
    def _obs_to_param(self, obs_list, ego_state=None):
        """
        장애물 정보를 NMPC 파라미터로 변환

        Args:
            obs_list: 장애물 리스트
            ego_state: (x, y, vx, vy) - ego 위치 및 속도 (접근 속도 계산용)
        """
        k       = np.arange(N)              # 시간 스텝 인덱스 [0,1,...,N-1]
        sd      = np.zeros((2*MAX_OBS, N))  # 각 장애물의 (s,d) 좌표
        gamma   = np.zeros(MAX_OBS)         # 각 장애물의 가중치
        obs_traj_full = []                  # 장애물 궤적 리스트

        for i, ob in enumerate(obs_list[:MAX_OBS]):
            xy = np.c_[ ob.x + k*ob.vx*DT,
                        ob.y + k*ob.vy*DT ]         # 등속 운동 가정
            sd_i = self._cart2frenet(xy)
            sd[i,            :] = sd_i[:,0]         # s
            sd[i+MAX_OBS,    :] = sd_i[:,1]         # d

            # 장애물 가중치 (접근 속도 기반 동적 가중치)
            if ob.label == "None":
                gamma[i] = 0.0
            else:
                # 장애물 절대 속도
                speed = np.sqrt(ob.vx**2 + ob.vy**2)

                if speed < 0.5:  # 정적 장애물
                    gamma[i] = 0.5
                else:  # 동적 장애물
                    if ego_state is None:
                        # ego 정보 없으면 기본값
                        gamma[i] = 0.8
                    else:
                        # ego 상태 파싱
                        ego_x, ego_y, ego_vx, ego_vy = ego_state

                        # ego → 장애물 방향 벡터
                        dx = ob.x - ego_x
                        dy = ob.y - ego_y
                        dist = np.sqrt(dx**2 + dy**2) + 1e-9
                        dir_x = dx / dist  # 정규화
                        dir_y = dy / dist

                        # 상대 속도 (장애물 기준)
                        rel_vx = ob.vx - ego_vx
                        rel_vy = ob.vy - ego_vy

                        # 접근 속도 = -dot(방향, 상대속도)
                        # 양수: 서로 접근, 음수: 서로 멀어짐
                        approach_speed = -(dir_x * rel_vx + dir_y * rel_vy)

                        if approach_speed > 0:  # 접근하는 경우
                            # 접근 속도에 비례하여 가중치 증가 (0.8 ~ 4.0)
                            # 10 m/s 접근 시 6.0배, 5 m/s 접근 시 4.9배
                            gamma[i] = 0.8 + min(approach_speed * 0.22, 2.2) + 3.0
                        else:  # 멀어지는 경우
                            gamma[i] = 0.8  # 낮은 가중치

            obs_traj_full.append((xy[:,0], xy[:,1]))    # (xo, yo)

        self.obs_traj_full = obs_traj_full

        self.sd_flat = sd.ravel()   # 2D → 1D 평탄화
        self.gamma = gamma
    
    # --------------------
    def _build_symbolic_problem(self):
        # 변수
        s       = ca.MX.sym('s', N)             # 경로 진행 좌표 (Frenet s)
        d       = ca.MX.sym('d', N)             # 경로 횡오프셋 (Frenet d)
        dpsi    = ca.MX.sym('dpsi', N)          # 경로 헤딩 오차
        v       = ca.MX.sym('v', N)             # 속도
        a       = ca.MX.sym('a', N-1)           # 가속도 입력
        δ       = ca.MX.sym('δ', N-1)           # 조향각 입력
        x_opt   = ca.vertcat(s,d,dpsi,v,a,δ)    # 최적화 변수 벡터

        # 파라미터
        p_init  = ca.MX.sym('init', 6)                  # 초기 상태 (s0,d0,dψ0,v0,a0,δ0)
        p_obs   = ca.MX.sym('obs', 2*MAX_OBS*N)         # 장애물 (s,d) 전 시점 플랫
        p_gamma = ca.MX.sym('gamma', MAX_OBS)           # 장애물 가중치 γ
        p_goal  = ca.MX.sym('goal', 1)                  # [추가] 목표 s
        p_all   = ca.vertcat(p_init, p_obs, p_gamma, p_goal)    # 전체 파라미터 벡터

        # 비용, 제약 초기화
        cost, g, lbg, ubg = 0, [], [], []

        # [추가] 축별 정적 하중 (앞/뒤 축 전체 하중)
        Fz_f0 = vehicle_m * gravity * vehicle_lr / (vehicle_lf + vehicle_lr)   # 앞축 전체 수직하중
        Fz_r0 = vehicle_m * gravity * vehicle_lf / (vehicle_lf + vehicle_lr)   # 뒤축 전체 수직하중

        # 초기 상태 제약 (upper/lower)
        g += [s[0] - p_init[0], d[0] - p_init[1], dpsi[0] - p_init[2], v[0] - p_init[3]]
        lbg += [0]*4
        ubg += [0]*4

        # 동역학·제약·비용
        for k in range(N-1):
            # CONSTRAINT: Vehicle Dynamics
            s_next    = s[k] + v[k]*ca.cos(dpsi[k])*DT
            d_next    = d[k] + v[k]*ca.sin(dpsi[k])*DT
            dpsi_next = dpsi[k] + v[k]/vehicle_wb*ca.tan(δ[k])*DT
            v_next    = v[k] + a[k]*DT
            
            g += [s[k+1]-s_next, d[k+1]-d_next, dpsi[k+1]-dpsi_next, v[k+1]-v_next]
            lbg += [0]*4; ubg += [0]*4

            # CONSTRAINT: road boundary
            g.append(d[k])
            lbg.append(-5.0)
            ubg.append(5.0)

            # CONSTRAINT: acceleration  (A_MIN ~ A_MAX)
            g.append(a[k])
            lbg.append(A_MIN)
            ubg.append(A_MAX)

            # CONSTRAINT: steer
            g.append(δ[k])          
            lbg.append(-STEER_MAX)        
            ubg.append(STEER_MAX)      

            # CONSTRAINT: steer rate
            if k > 0:
                g.append((δ[k]-δ[k-1]) / DT)          
                lbg.append(-STEER_RATE_MAX)        
                ubg.append(STEER_RATE_MAX)

            # CONSTRAINT: velocity upper/lower (v[k+1])
            g.append(v[k+1])
            lbg.append(V_MIN)
            ubg.append(V_MAX)

            # COST: tracking + control input + velocity tracking
            cost += ( w_d*d[k]**2 + w_dpsi*dpsi[k]**2 + w_acc*a[k]**2  + w_del*δ[k]**2 + w_v*(v[k] - v_target)**2 )

            if k > 0:
                d_delta = δ[k] - δ[k-1]     # 조향 변화량
                d_a     = a[k] - a[k-1]     # 가속도 변화량(jerk 비슷)

                cost += w_deldot * d_delta**2
                cost += w_jerk   * d_a**2   # (원하면 끄거나 줄여도 됨)   

            # ======================================================
            # [추가] TIRE USAGE COST (하중이동 고려한 마찰한계)
            # ======================================================
            # 횡가속도: 조향각 기반 (키네매틱 모델)
            # δ 크면 → a_lat 크면 → 타이어 사용률 λ 증가
            # 급커브에서 경로 추종하려면 δ 커야 함 → λ 증가 → 속도 줄여야 함
            a_lat = v[k]**2 * ca.tan(δ[k]) / vehicle_wb

            # 로드 트랜스퍼 (좌우 하중 이동), clamp로 saturation
            dFz_lat = (vehicle_m * vehicle_h_cg_z * a_lat) / vehicle_t_track

            dFz_lat_f = ca.fmax(ca.fmin(dFz_lat, 0.5*Fz_f0), -0.5*Fz_f0)
            dFz_lat_r = ca.fmax(ca.fmin(dFz_lat, 0.5*Fz_r0), -0.5*Fz_r0)

            # 유효 수직하중 (각 축 기준, 좌/우 합산)
            # 주의: 물리적으로는 fabs() 필요하지만, kinematic 근사 모델에서는
            # 부호 유지 시 수렴성이 더 좋음 (경험적 튜닝)
            Fz_f_eff = 0.5*Fz_f0 - 0.5*dFz_lat_f
            Fz_r_eff = 0.5*Fz_r0 - 0.5*dFz_lat_r

            # 바닥값 클램핑 (분모가 0 근처로 안 가도록)
            Fz_f_eff = ca.fmax(Fz_f_eff, 100.0)
            Fz_r_eff = ca.fmax(Fz_r_eff, 100.0)

            # 힘 분배 (단순 모델: 종방향은 전부 뒤축, 횡은 lr/wb, lf/wb 비율)
            Fx_r = vehicle_m * a[k]           # 전체 longitudinal force (후륜 구동 가정)
            Fy_t = vehicle_m * a_lat          # 전체 lateral force
            Fy_f = Fy_t * vehicle_lr / vehicle_wb      # 앞바퀴 lateral force (축 기준)
            Fy_r = Fy_t * vehicle_lf / vehicle_wb      # 뒷바퀴 lateral force (축 기준)

            # 타이어 사용률 제곱 (λ^2) 형태
            lamb_f_sq = (Fy_f/2)**2 / ((mu_lat * Fz_f_eff + eps)**2)
            lamb_r_sq = ((Fx_r/2)**2 / ((mu_long * Fz_r_eff + eps)**2) +
                         (Fy_r/2)**2 / ((mu_lat  * Fz_r_eff + eps)**2))

            # 코스트는 그대로: 큰 축만 가중치
            lambda_max_sq = ca.fmax(lamb_f_sq, lamb_r_sq)

            cost += w_lambda * lambda_max_sq

            # ======================================================

            # COST: obstacles (smooth potential field)
            # [수정] 차량 중심 = CG (후륜에서 lr=1.5m 앞)
            for i in range(MAX_OBS):
                s_o = p_obs[i*N + k]
                d_o = p_obs[(i+MAX_OBS)*N + k]
                gamma_i = p_gamma[i]

                # 차량 CG 위치 (Frenet 좌표계: 후륜 기준 s 방향으로 +lr)
                # dpsi는 헤딩 오차이므로 절대 각도로 사용 불가
                s_cg = s[k] + vehicle_lr
                d_cg = d[k]

                dx = s_cg - s_o
                dy = d_cg - d_o
                dist2 = dx*dx + dy*dy
                dist  = ca.sqrt(dist2 + 1e-9)    # center-to-center 거리 [m]

                # edge distance: 장애물 경계까지 거리 (음수면 겹침)
                d_edge = dist - R_safe           # >0: 안전, =0: 딱 경계, <0: 침범

                # ---------- 1) 가우시안 형태의 부드러운 회피 (영향권 바깥) ----------
                # d_edge ≥ R_infl: cost = 0 (영향 없음)
                # d_edge = 0:      cost = 1 (안전 반경 경계에서 최대)
                # 0 < d_edge < R_infl: 가우시안 감소
                sigma = R_infl / 3.0  # 표준편차 (영향권의 1/3, 99.7% 범위를 R_infl로)
                gaussian_factor = ca.exp(-0.5 * ((d_edge - 0) / sigma)**2)  # d_edge=0에서 최대 1
                # d_edge > R_infl이면 자동으로 0에 가까워짐
                cost += gamma_i * w_obs_near * gaussian_factor

                # ---------- 2) 안전 반경 내부 침범 시 강한 가중치 ----------
                inside = ca.fmax(0, -d_edge)        # d_edge<0이면 양수 (얼마나 겹쳤는지)
                cost += gamma_i * w_obs_inside * (inside**2)

        # ======================================================
        # 마지막 스텝 (k=N-1) 제약 및 비용 추가
        # ======================================================
        # CONSTRAINT: road boundary at final step
        g.append(d[N-1])
        lbg.append(-3.5)
        ubg.append(3.5)

        # COST: final step states (tracking costs)
        cost += w_d*d[N-1]**2 + w_dpsi*dpsi[N-1]**2 + w_v*(v[N-1] - v_target)**2

        # COST: goal point (목표 진행 유도)
        # 목표에 못 미친 경우에만 페널티 (지나치는 건 OK)
        shortfall = ca.fmax(0, p_goal - s[N-1])
        cost += w_goal * shortfall**2

        # 솔버
        nlp = {'x':x_opt, 'p':p_all, 'f':cost, 'g':ca.vertcat(*g)}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 40,                   # 최대 반복 제한 단축 (계산 시간 단축)
            'ipopt.tol': 1e-3,                      # 수렴 tolerance 완화 (빠른 종료)
            'ipopt.acceptable_tol': 5e-3,           # acceptable 해 tolerance 완화
            'ipopt.acceptable_iter': 8,             # acceptable 8회면 종료
            'ipopt.warm_start_init_point': 'yes'    # warm start 명시
        }
        self.solver = ca.nlpsol('solver','ipopt', nlp, opts)
        
        # 저장
        self.lbg     = np.array(lbg)
        self.ubg     = np.array(ubg)
        self.x_opt   = x_opt
        self.p_size  = int(p_all.numel())
        
    # --------------------
    def solve(self, init_state, warm=None, goal_s=None):
        """
        init_state: (s0, d0, dpsi0, v0, a0, δ0)
        goal_s:     목표 s (None이면 전체 경로 끝점 self.s_goal 사용)
        """
        if goal_s is None:
            goal_s = self.s_goal

        # 현재 목표 저장 (get_summary()에서 사용)
        self.current_goal_s = goal_s

        p = np.zeros(self.p_size)
        # [0:6) init
        p[:6] = init_state

        # [6:6+sd_flat) obs (s,d)
        idx_sd_end = 6 + self.sd_flat.size
        p[6:idx_sd_end] = self.sd_flat

        # [idx_sd_end: idx_sd_end+MAX_OBS) gamma
        p[idx_sd_end:idx_sd_end+MAX_OBS] = self.gamma

        # [마지막] goal_s
        p[idx_sd_end+MAX_OBS] = goal_s

        # warm-start
        if warm is None:
            x0 = np.zeros(self.x_opt.numel())
            # 상태 초기값: s, d, dpsi, v
            x0[0],x0[N],x0[2*N],x0[3*N] = init_state[:4]
            # [수정] 제어 입력 초기값: 현재 a, δ로 설정 (0 대신)
            x0[4*N:5*N-1] = init_state[4]  # a0로 전체 horizon 초기화
            x0[5*N-1:6*N-2] = init_state[5]  # δ0로 전체 horizon 초기화
        else:
            # [수정] 이전 해를 shift해서 재사용 (시간 진행 반영)
            x0 = np.zeros(self.x_opt.numel())
            # 상태: [1:N] → [0:N-1], 마지막은 이전 마지막값 유지
            x0[0:N-1] = warm[1:N]          # s shift
            x0[N-1] = warm[N-1]            # s 마지막
            x0[N:2*N-1] = warm[N+1:2*N]    # d shift
            x0[2*N-1] = warm[2*N-1]        # d 마지막
            x0[2*N:3*N-1] = warm[2*N+1:3*N]  # dpsi shift
            x0[3*N-1] = warm[3*N-1]        # dpsi 마지막
            x0[3*N:4*N-1] = warm[3*N+1:4*N]  # v shift
            x0[4*N-1] = warm[4*N-1]        # v 마지막
            # 제어: [1:N-1] → [0:N-2], 마지막은 이전 마지막값
            x0[4*N:5*N-2] = warm[4*N+1:5*N-1]  # a shift
            x0[5*N-2] = warm[5*N-2]        # a 마지막
            x0[5*N-1:6*N-3] = warm[5*N:6*N-2]  # δ shift
            x0[6*N-3] = warm[6*N-3]        # δ 마지막

        self.sol = self.solver(x0=x0, p=p, lbg=self.lbg, ubg=self.ubg)['x'].full().ravel()

        return self.sol
    
    
    # --------------------
    def get_summary(self):
        # 1. State 파싱
        idx = 0
        s_sol = self.sol[idx:idx+N]; idx += N
        d_sol = self.sol[idx:idx+N]; idx += N
        dpsi_sol = self.sol[idx:idx+N]; idx += N
        v_sol = self.sol[idx:idx+N]; idx += N
        a_sol = self.sol[idx:idx+N-1]; idx += N-1
        δ_sol = self.sol[idx:idx+N-1]

        # 2. 첫 제어 입력
        a0 = float(a_sol[0])
        δ0 = float(δ_sol[0])

        # 3. Frenet → Cartesian 변환
        idx_seg = np.searchsorted(self.ref_s, s_sol, side='right') - 1      # 세그먼트 인덱스
        idx_seg = np.clip(idx_seg, 0, len(self.ref_s)-2)                    # 경계처리
        s0 = self.ref_s[idx_seg]
        seg_len = self.ref_s[idx_seg+1] - s0
        ratio = np.divide(s_sol - s0, seg_len, out=np.zeros_like(s_sol), where=seg_len>0)
        base_xy = self.ref_xy[idx_seg] + ratio[:,None] * (self.ref_xy[idx_seg+1] - self.ref_xy[idx_seg])
        path_xy = base_xy + d_sol[:,None] * self.seg_n[idx_seg]
        x_sol, y_sol = path_xy[:,0], path_xy[:,1]


        # 축별 정적 하중(좌/우 합산)
        Fz_f0 = vehicle_m * gravity * vehicle_lr / (vehicle_lf + vehicle_lr)        # 앞바퀴 1개당, 2개면 ×2
        Fz_r0 = vehicle_m * gravity * vehicle_lf / (vehicle_lf + vehicle_lr)        # 뒷바퀴 1개당, 2개면 ×2

        # 동역학 계산
        a_long = a_sol                                              # 종가속도
        a_lat = v_sol[:-1]**2 * np.tan(δ_sol) / vehicle_wb          # 횡가속도
        Fx_r = vehicle_m * a_long                                   # 전체 longitudinal force (후륜 구동 가정)
        Fy_t = vehicle_m * a_lat                                    # 전체 lateral force
        Fy_f = Fy_t * vehicle_lr / vehicle_wb                       # 앞바퀴 lateral force
        Fy_r = Fy_t * vehicle_lf / vehicle_wb                       # 뒷바퀴 lateral force

        # 측면 하중 이동 (로드트랜스퍼, 좌/우 합산)
        ΔFz_lat = (vehicle_m * vehicle_h_cg_z * a_lat) / vehicle_t_track
        Fz_f_eff = Fz_f0 / 2 - np.abs(ΔFz_lat) / 2
        Fz_r_eff = Fz_r0 / 2 - np.abs(ΔFz_lat) / 2

        # 타이어 사용률 계산
        λ_f = np.abs(Fy_f/2) / (mu_lat * Fz_f_eff + 1e-9)
        λ_r = np.sqrt((np.abs(Fx_r/2)/(mu_long*Fz_r_eff+1e-9))**2 +
                        (np.abs(Fy_r/2)/(mu_lat*Fz_r_eff+1e-9))**2)
        λ_max = float(np.maximum(λ_f, λ_r).max())

        # 5. 장애물 최소거리
        d_min = np.inf
        for (xo, yo) in self.obs_traj_full:
            d_k = np.hypot(x_sol - xo, y_sol - yo)  # 동일 시간대 비교
            d_min = min(d_min, d_k.min())

        # ======================================================
        # 6. 타이어 마찰력 계산 (첫 스텝만 : 현재 - 실시간 출력용)
        # ======================================================
        # 첫 스텝 기준 타이어 힘
        F_long = float(Fx_r[0])                         # 종방향 힘 [N]
        F_lat = float(Fy_t[0])                          # 횡방향 힘 [N]
        F_total = float(np.sqrt(F_long**2 + F_lat**2))  # 총 힘 [N]

        # 첫 스텝 기준 타이어 수직하중 및 사용률
        Fz_f_eff_0 = float(Fz_f_eff[0])                 # 앞바퀴 유효 수직하중 [N]
        Fz_r_eff_0 = float(Fz_r_eff[0])                 # 뒷바퀴 유효 수직하중 [N]
        lambda_f_0 = float(λ_f[0])                      # 앞바퀴 타이어 사용률
        lambda_r_0 = float(λ_r[0])                      # 뒷바퀴 타이어 사용률

        tire_metrics = {
            'F_long': F_long,
            'F_lat': F_lat,
            'F_total': F_total,
            'Fz_f_eff': Fz_f_eff_0,
            'Fz_r_eff': Fz_r_eff_0,
            'lambda_f': lambda_f_0,
            'lambda_r': lambda_r_0,
            'lambda_max': λ_max
        }

        # ======================================================
        # 7. 비용항 분석 (시각화용)
        # ======================================================

        # 각 비용항 계산 (horizon 전체 합산)
        # 주의: 최적화 문제는 루프(k=0~N-2) + 마지막 스텝(k=N-1) 별도 추가
        # 따라서 전체 N개 스텝 모두 계산해야 함
        cost_d = float(np.sum(w_d * d_sol**2))  # 전체 N개 스텝
        cost_dpsi = float(np.sum(w_dpsi * dpsi_sol**2))
        cost_v = float(np.sum(w_v * (v_sol - v_target)**2))
        cost_acc = float(np.sum(w_acc * a_sol**2))  # N-1개 (제어 입력)
        cost_del = float(np.sum(w_del * δ_sol**2))

        # 조향 변화 (k>0부터)
        if len(δ_sol) > 1:
            cost_deldot = float(np.sum(w_deldot * np.diff(δ_sol)**2))
        else:
            cost_deldot = 0.0

        # jerk (k>0부터)
        if len(a_sol) > 1:
            cost_jerk = float(np.sum(w_jerk * np.diff(a_sol)**2))
        else:
            cost_jerk = 0.0

        # 타이어 사용률 비용 (horizon 전체)
        # 축별 정적 하중
        Fz_f0_const = vehicle_m * gravity * vehicle_lr / (vehicle_lf + vehicle_lr)
        Fz_r0_const = vehicle_m * gravity * vehicle_lf / (vehicle_lf + vehicle_lr)

        # 하중이동 고려한 타이어 사용률 제곱 (물리량 해석용 - abs 사용)
        ΔFz_lat_cost = (vehicle_m * vehicle_h_cg_z * a_lat) / vehicle_t_track
        Fz_f_eff_all = np.maximum(0.5*Fz_f0_const - 0.5*np.abs(ΔFz_lat_cost), 100.0)
        Fz_r_eff_all = np.maximum(0.5*Fz_r0_const - 0.5*np.abs(ΔFz_lat_cost), 100.0)

        lamb_f_sq = (Fy_f/2)**2 / ((mu_lat * Fz_f_eff_all + 1e-6)**2)
        lamb_r_sq = ((Fx_r/2)**2 / ((mu_long * Fz_r_eff_all + 1e-6)**2) +
                     (Fy_r/2)**2 / ((mu_lat * Fz_r_eff_all + 1e-6)**2))
        lambda_max_sq = np.maximum(lamb_f_sq, lamb_r_sq)
        cost_lambda = float(np.sum(w_lambda * lambda_max_sq))

        # 목표 진행 (마지막 스텝)
        # solve()에서 저장된 current_goal_s 사용 (경로 끝이 아닌 실제 목표)
        goal_s_actual = getattr(self, 'current_goal_s', self.s_goal)
        shortfall = max(0, goal_s_actual - s_sol[-1])  # 목표에 못 미친 거리
        cost_goal = float(w_goal * shortfall**2)

        # ======================================================
        # 장애물 비용 계산 (최적화 문제와 동일한 로직)
        # ======================================================
        cost_obs = 0.0

        # 장애물 정보가 있는 경우에만 계산
        if hasattr(self, 'sd_flat') and hasattr(self, 'gamma'):
            # sd_flat 재구성: [MAX_OBS x N] s 좌표, [MAX_OBS x N] d 좌표
            sd_matrix = self.sd_flat.reshape(2*MAX_OBS, N)

            for k in range(N-1):  # 최적화 문제와 동일하게 N-1까지
                # 차량 CG 위치 (Frenet 좌표계: 후륜 기준 s 방향으로 +lr)
                s_cg = s_sol[k] + vehicle_lr
                d_cg = d_sol[k]

                for i in range(MAX_OBS):
                    s_o = sd_matrix[i, k]                    # 장애물 s 좌표
                    d_o = sd_matrix[i + MAX_OBS, k]          # 장애물 d 좌표
                    gamma_i = self.gamma[i]

                    # 거리 계산
                    dx = s_cg - s_o
                    dy = d_cg - d_o
                    dist = np.sqrt(dx**2 + dy**2 + 1e-9)

                    # edge distance: 장애물 경계까지 거리
                    d_edge = dist - R_safe

                    # 1) 가우시안 형태의 부드러운 회피 (영향권 바깥)
                    sigma = R_infl / 3.0
                    gaussian_factor = np.exp(-0.5 * ((d_edge - 0) / sigma)**2)
                    cost_obs += gamma_i * w_obs_near * gaussian_factor

                    # 2) 안전 반경 내부 침범 시 강한 가중치
                    inside = max(0, -d_edge)
                    cost_obs += gamma_i * w_obs_inside * (inside**2)

        cost_obs = float(cost_obs)

        # 총 비용
        cost_total = (cost_d + cost_dpsi + cost_v + cost_acc + cost_del +
                      cost_deldot + cost_jerk + cost_lambda + cost_goal + cost_obs)

        cost_breakdown = {
            'cost_d': cost_d,
            'cost_dpsi': cost_dpsi,
            'cost_v': cost_v,
            'cost_acc': cost_acc,
            'cost_del': cost_del,
            'cost_deldot': cost_deldot,
            'cost_jerk': cost_jerk,
            'cost_lambda': cost_lambda,
            'cost_goal': cost_goal,
            'cost_obs': cost_obs,
            'cost_total': cost_total
        }

        return a0, δ0, λ_max, float(d_min), tire_metrics, cost_breakdown

    # --------------------
    def plot(self, obs_list=None, title=None):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib import cm, colors

        # 해 벡터 파싱
        idx = 0
        s_sol = self.sol[idx:idx+N];           idx += N
        d_sol = self.sol[idx:idx+N]

        # Frenet → Cartesian
        idx_seg = np.searchsorted(self.ref_s, s_sol, side='right') - 1
        idx_seg = np.clip(idx_seg, 0, len(self.ref_s)-2)
        s0      = self.ref_s[idx_seg]
        seg_len = self.ref_s[idx_seg+1] - s0
        ratio   = np.divide(s_sol - s0, seg_len, out=np.zeros_like(s_sol),
                            where=seg_len>0)
        base_xy = self.ref_xy[idx_seg] + ratio[:,None] * \
                (self.ref_xy[idx_seg+1] - self.ref_xy[idx_seg])
        path_xy = base_xy + d_sol[:,None] * self.seg_n[idx_seg]

        # 기본 설정
        fig, ax = plt.subplots(figsize=(9,4.5))
        cmap, norm = cm.cool, colors.Normalize(0, N-2)

        # Planned path
        pts = path_xy.reshape(-1,1,2)
        seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc  = LineCollection(seg, cmap=cmap, norm=norm, linewidths=3,
                            label='Planned')
        lc.set_array(np.arange(len(seg)))
        ax.add_collection(lc)

        # ref path
        ax.plot(self.ref_xy[:,0], self.ref_xy[:,1],
                '--', c='gray', lw=1, label='Reference')

        # obstacles
        if obs_list:
            k = np.arange(N)
            for ob in obs_list:
                xo = ob.x + k*ob.vx*DT
                yo = ob.y + k*ob.vy*DT
                pts = np.c_[xo,yo].reshape(-1,1,2)
                seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
                ol  = LineCollection(seg, cmap=cmap, norm=norm,
                                    linestyles='dashed', linewidths=2,
                                    label=f'Obs-{ob.label}')
                ol.set_array(np.arange(len(seg)))
                ax.add_collection(ol)

        ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
        ax.axis('equal'); ax.grid(True)
        if title: ax.set_title(title)
        ax.legend(loc='upper right')
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([]); plt.colorbar(sm, ax=ax, label='step')
        plt.show()

# ============================================================================
# [추가] ROS 노드 클래스
# - 기존: __main__에서 직접 실행 (테스트용 하드코딩)
# - 변경: ROS 노드 클래스로 구조화, 모라이와 실시간 연동
# ============================================================================
class NSTP_ROS_Node:
    def __init__(self):
        rospy.init_node('nstp_planner', anonymous=True)

        # ROS Parameters
        self.rate = rospy.Rate(10)  # 10Hz

        # ────────────────────────────────────────────────────────────────
        # [추가] 제어 파라미터 (ROS 파라미터로 설정 가능)
        # ────────────────────────────────────────────────────────────────
        self.target_velocity = rospy.get_param('~target_velocity', 10.0)  # 목표 속도 [m/s]
        self.use_velocity_control = rospy.get_param('~use_velocity_control', False)  # 기본: 가속도 제어 모드
        self.goal_lookahead = rospy.get_param('~goal_lookahead', 50)  # 목표점 인덱스 오프셋 (Horizon보다 충분히 앞)
        self.visualize_cost = rospy.get_param('~visualize_cost', True)  # 비용항 시각화 플래그

        rospy.loginfo(f"Control parameters: target_velocity={self.target_velocity} m/s, "
                     f"velocity_control={self.use_velocity_control}, "
                     f"goal_lookahead={self.goal_lookahead} indices, "
                     f"visualize_cost={self.visualize_cost}")

        # Ego state
        self.ego_x = 0.0
        self.ego_y = 0.0
        self.ego_vx = 0.0
        self.ego_vy = 0.0
        self.ego_heading = 0.0
        self.ego_accel = 0.0
        self.ego_steer = 0.0
        self.ego_data_received = False

        # ────────────────────────────────────────────────────────────────
        # [추가] tf broadcaster (RViz 카메라 자동 추적용)
        # ────────────────────────────────────────────────────────────────
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        # ────────────────────────────────────────────────────────────────
        # 데이터 로깅 파일 초기화
        # ────────────────────────────────────────────────────────────────
        self.log_file = None
        self.start_time = None  # 시작 시간 (로그 시간 0초부터 시작용)

        if ENABLE_DATA_LOGGING:
            try:
                self.log_file = open(log_filename, 'w')

                # 헤더 작성 (각 열이 무엇을 나타내는지 설명)
                header = (
                    "# NSTP Data Log\n"
                    "# Columns:\n"
                    "# 1:Time(s) 2:SolverTime(ms) 3:X(m) 4:Y(m) 5:V(m/s) "
                    "6:AccelCmd(m/s2) 7:SteerCmd(rad) 8:FrictionLimit "
                    "9:F_long(N) 10:F_lat(N) 11:F_total(N) "
                    "12:Fz_f_eff(N) 13:Fz_r_eff(N) 14:lambda_f 15:lambda_r 16:d_min(m) "
                    "17:cost_d 18:cost_dpsi 19:cost_v 20:cost_acc 21:cost_del "
                    "22:cost_deldot 23:cost_jerk 24:cost_lambda 25:cost_goal 26:cost_obs 27:cost_total\n"
                )
                self.log_file.write(header)
                self.log_file.flush()

                rospy.loginfo(f"Data logging enabled: {log_filename}")

                # ROS 종료 시 파일 닫기 콜백 등록
                rospy.on_shutdown(self.close_log_file)

            except Exception as e:
                rospy.logerr(f"Failed to create log file: {e}")
                self.log_file = None
        else:
            rospy.loginfo("Data logging disabled (ENABLE_DATA_LOGGING = False)")

        # ────────────────────────────────────────────────────────────────
        # [변경] Reference Path 로딩 방식
        # - 기존: 하드코딩된 사인파 경로 (x = np.linspace(0, 40, 200), y = 5*np.sin(0.15*x))
        # - 변경: kcity.txt 파일에서 실제 글로벌 경로 로드
        # ────────────────────────────────────────────────────────────────
        path_file = rospy.get_param('~path_file', '/home/yhj/catkin_ws/src/nmpc_controller/map/kcity.txt')
        ref_path = self.load_path(path_file)
        self.planner = NSTP(ref_path)
        rospy.loginfo(f"Loaded reference path: {len(ref_path)} points")

        # ────────────────────────────────────────────────────────────────
        # [변경] 장애물 리스트 초기화 + /Object_topic 구독
        # ────────────────────────────────────────────────────────────────
        self.obstacles = []  # Obstacle 객체 리스트

        # /Object_topic: npc_list, obstacle_list, pedestrian_list 포함
        self.obj_sub = rospy.Subscriber(
            '/Object_topic',
            ObjectStatusList,
            self.object_callback
        )

        # ────────────────────────────────────────────────────────────────
        # [추가] ROS Subscribers
        # - 모라이 /Ego_topic에서 차량 상태 실시간 수신
        # ────────────────────────────────────────────────────────────────
        self.ego_sub = rospy.Subscriber('/Ego_topic', EgoVehicleStatus, self.ego_callback)

        # ────────────────────────────────────────────────────────────────
        # [추가] ROS Publishers
        # - /ctrl_cmd: 모라이 제어 명령 (실제 차량 제어)
        # - /nstp_control: 제어 명령 디버그용 [a0, deltaa0, lambda_max, d_min]
        # - RViz 시각화
        # ────────────────────────────────────────────────────────────────
        self.enable_visualization = rospy.get_param('~enable_visualization', True)

        self.ctrl_cmd_pub = rospy.Publisher('/ctrl_cmd_0', CtrlCmd, queue_size=1)
        self.control_pub = rospy.Publisher('/nstp_control', Float64MultiArray, queue_size=1)

        if self.enable_visualization:
            self.ref_path_pub = rospy.Publisher('/nstp/ref_path', Path, queue_size=1, latch=True)
            self.planned_path_pub = rospy.Publisher('/nstp/planned_path', Marker, queue_size=1)
            self.ego_marker_pub = rospy.Publisher('/nstp/ego_arrow', Marker, queue_size=1)
            self.obs_marker_pub = rospy.Publisher('/nstp/obstacles', Marker, queue_size=10)
            # Publish reference path once
            self.publish_ref_path()
            rospy.loginfo("RViz visualization enabled")

        rospy.loginfo("NSTP ROS Node initialized")

    # ────────────────────────────────────────────────────────────────
    # [추가] 경로 파일 로드 함수
    # - 기존: 없음 (코드에 직접 하드코딩)
    # - 추가: txt 파일에서 글로벌 경로 로드
    # ────────────────────────────────────────────────────────────────
    def load_path(self, filename):
        """kcity.txt에서 경로 로드"""
        try:
            data = np.loadtxt(filename)
            # 첫 두 열만 사용 (x, y), z는 무시
            return data[:, :2]
        except Exception as e:
            rospy.logerr(f"Failed to load path file: {e}")
            # Fallback: 간단한 직선 경로
            x = np.linspace(0, 100, 500)
            y = np.zeros_like(x)
            return np.c_[x, y]

    # ────────────────────────────────────────────────────────────────
    # [추가] RViz 시각화 함수
    # - 기존: matplotlib 창으로 시각화 (plot() 메서드)
    # - 추가: RViz에서 실시간 경로 시각화 (ROS Path 메시지)
    # ────────────────────────────────────────────────────────────────
    def publish_ref_path(self):
        """기준 경로를 RViz에 발행"""
        path_msg = Path()
        path_msg.header.frame_id = "map"
        path_msg.header.stamp = rospy.Time.now()

        for point in self.planner.ref_xy:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = point[0]
            pose.pose.position.y = point[1]
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.ref_path_pub.publish(path_msg)
        rospy.loginfo("Published reference path to /nstp/ref_path")

    # ────────────────────────────────────────────────────────────────
    # [추가] 모라이 Ego 토픽 콜백
    # - 기존: 없음 (하드코딩된 init 상태)
    # - 추가: 실시간 차량 상태 수신 및 파싱 + tf broadcast
    # ────────────────────────────────────────────────────────────────
    def ego_callback(self, msg):
        """모라이 Ego topic callback"""
        self.ego_x = msg.position.x
        self.ego_y = msg.position.y

        # 속도: velocity.x, velocity.y는 차량 좌표계 기준
        self.ego_vx = msg.velocity.x
        self.ego_vy = msg.velocity.y

        # 헤딩각: degree -> radian 변환
        self.ego_heading = math.radians(msg.heading)

        # 가속도
        self.ego_accel = msg.acceleration.x

        # 조향각: degree -> radian 변환
        self.ego_steer = math.radians(msg.wheel_angle)

        self.ego_data_received = True

        # ────────────────────────────────────────────────────────────────
        # [추가] ego 위치를 tf로 broadcast (RViz 카메라 자동 추적용)
        # ────────────────────────────────────────────────────────────────
        t = TransformStamped()
        t.header.stamp = rospy.Time.now()
        t.header.frame_id = "map"
        t.child_frame_id = "ego_vehicle"

        # 위치
        t.transform.translation.x = self.ego_x
        t.transform.translation.y = self.ego_y
        t.transform.translation.z = 0.0

        # 방향 (yaw -> quaternion)
        qz = math.sin(self.ego_heading / 2.0)
        qw = math.cos(self.ego_heading / 2.0)
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw

        self.tf_broadcaster.sendTransform(t)

    # ────────────────────────────────────────────────────────────────
    # [추가] /Object_topic 콜백: 정적 + 동적 장애물을 NSTP용 Obstacle 리스트로 변환
    # ────────────────────────────────────────────────────────────────
    def object_callback(self, msg):
        """
        /Object_topic (ObjectStatusList) 콜백
        - msg.npc_list: 동적 차량들
        - msg.obstacle_list: 정적/저속 장애물 (예: RedBarrel)
        """
        candidates = []

        # 1) 동적 차량 (npc_list)
        for npc in msg.npc_list:
            x  = npc.position.x
            y  = npc.position.y

            # [변경] 속도: km/h → m/s, 차량 local frame → map frame
            heading = math.radians(npc.heading)  # deg → rad

            v_forward_kmh = npc.velocity.x      # 차량 진행 방향 속도 (km/h 가정)
            v_side_kmh    = npc.velocity.y      # 차량 좌/우 방향 속도 (km/h 가정)

            v_forward = v_forward_kmh / 3.6     # m/s
            v_side    = v_side_kmh / 3.6        # m/s

            # local → world 변환
            vx_world = v_forward * math.cos(heading) - v_side * math.sin(heading)
            vy_world = v_forward * math.sin(heading) + v_side * math.cos(heading)

            candidates.append(
                Obstacle(x=x, y=y, vx=vx_world, vy=vy_world, label="npc")
            )

        # 2) 정적/기타 장애물 (obstacle_list)
        for obs in msg.obstacle_list:
            x  = obs.position.x
            y  = obs.position.y

            # [변경] 속도: km/h → m/s, local → world (정적이면 0이라 영향 없음)
            heading = math.radians(obs.heading)  # deg → rad

            v_forward_kmh = obs.velocity.x
            v_side_kmh    = obs.velocity.y

            v_forward = v_forward_kmh / 3.6
            v_side    = v_side_kmh / 3.6

            vx_world = v_forward * math.cos(heading) - v_side * math.sin(heading)
            vy_world = v_forward * math.sin(heading) + v_side * math.cos(heading)

            label = getattr(obs, "name", "static") or "static"

            candidates.append(
                Obstacle(x=x, y=y, vx=vx_world, vy=vy_world, label=label)
            )

        # 아무 장애물도 없으면 빈 리스트로
        if not candidates:
            self.obstacles = []
            return

        # Ego 기준 가까운 순으로 정렬해서 MAX_OBS 개만 사용
        if self.ego_data_received:
            ex, ey = self.ego_x, self.ego_y
            candidates.sort(
                key=lambda ob: (ob.x - ex)**2 + (ob.y - ey)**2
            )

        self.obstacles = candidates[:MAX_OBS]

    def cart_to_frenet_single(self, x, y):
        """단일 점을 Cartesian -> Frenet 좌표로 변환"""
        xy = np.array([[x, y]])
        sd = self.planner._cart2frenet(xy)
        return sd[0, 0], sd[0, 1]  # s, d

    # ────────────────────────────────────────────────────────────────
    # 로그 파일 종료 함수
    # ────────────────────────────────────────────────────────────────
    def close_log_file(self):
        """ROS 종료 시 로그 파일 닫기"""
        if hasattr(self, 'log_file') and self.log_file is not None:
            try:
                self.log_file.close()
                rospy.loginfo("Data log file closed")
            except Exception as e:
                rospy.logerr(f"Error closing log file: {e}")

    # ────────────────────────────────────────────────────────────────
    # [추가] 제어 명령 생성 함수
    # - NSTP 출력(가속도, 조향각)을 모라이 CtrlCmd로 변환
    # ────────────────────────────────────────────────────────────────
    def create_ctrl_cmd(self, accel, steering_angle):
        """
        NSTP 출력을 모라이 CtrlCmd 메시지로 변환

        Args:
            accel: 가속도 [m/s^2] - NSTP 계산값
            steering_angle: 조향각 [rad] - NSTP 계산값

        Returns:
            CtrlCmd 메시지
        """
        ctrl_cmd = CtrlCmd()

        # longlCmdType: 1=Throttle, 2=Velocity, 3=Acceleration
        if self.use_velocity_control:
            ctrl_cmd.longlCmdType = 2  # 속도 제어 모드
            ctrl_cmd.velocity = self.target_velocity
            ctrl_cmd.acceleration = 0.0
            ctrl_cmd.accel = 0.3  # 일정 throttle
            ctrl_cmd.brake = 0.0
        else:
            ctrl_cmd.longlCmdType = 3  # 가속도 제어 모드
            ctrl_cmd.acceleration = float(accel)
            ctrl_cmd.velocity = 0.0

            # [수정] 가속/제동 명령 변환: NMPC 계산값 범위 (A_MIN=-5, A_MAX=8)에 맞춤
            # 이전: /1.0, /3.0 → 강한 가속/제동 손실
            # 수정: A_MAX=8, -A_MIN=5 기준으로 정규화
            if accel >= 0:
                ctrl_cmd.accel = np.clip(accel / A_MAX, 0.0, 1.0)  # 0~8 m/s^2 → 0~1
                ctrl_cmd.brake = 0.0
            else:
                ctrl_cmd.accel = 0.0
                ctrl_cmd.brake = np.clip(-accel / (-A_MIN), 0.0, 1.0)  # 0~5 m/s^2 → 0~1

        # 조향각: radian
        # 후륜조향: 왼쪽 회전(+), 오른쪽 회전(-)
        ctrl_cmd.steering = steering_angle

        return ctrl_cmd

    # ────────────────────────────────────────────────────────────────
    # [추가] NSTP 계획 경로 시각화 함수
    # - 기존: 없음 (matplotlib으로만 출력)
    # - 추가: RViz에서 실시간 계획 경로 표시 (빨간색 LINE_STRIP)
    # ────────────────────────────────────────────────────────────────
    def publish_planned_path(self):
        """NSTP가 계획한 경로를 RViz에 발행 (빨간색)"""
        if self.planner.sol is None:
            return

        # Parse solution
        idx = 0
        s_sol = self.planner.sol[idx:idx+N]; idx += N
        d_sol = self.planner.sol[idx:idx+N]

        # Frenet -> Cartesian 변환
        idx_seg = np.searchsorted(self.planner.ref_s, s_sol, side='right') - 1
        idx_seg = np.clip(idx_seg, 0, len(self.planner.ref_s)-2)
        s0 = self.planner.ref_s[idx_seg]
        seg_len = self.planner.ref_s[idx_seg+1] - s0
        ratio = np.divide(s_sol - s0, seg_len, out=np.zeros_like(s_sol), where=seg_len>0)
        base_xy = self.planner.ref_xy[idx_seg] + ratio[:,None] * \
                  (self.planner.ref_xy[idx_seg+1] - self.planner.ref_xy[idx_seg])
        path_xy = base_xy + d_sol[:,None] * self.planner.seg_n[idx_seg]

        # Create LINE_STRIP Marker (빨간색으로 잘 보이게)
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "nstp_planned_path"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD

        # 경로의 모든 점을 LINE_STRIP으로 연결
        from geometry_msgs.msg import Point
        for point in path_xy:
            p = Point()
            p.x = point[0]
            p.y = point[1]
            p.z = 0.1  # 살짝 띄워서 바닥 경로와 겹치지 않게
            marker.points.append(p)

        # 선 굵기
        marker.scale.x = 0.3  # 선 두께 [m]

        # 빨간색 (잘 보이게)
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        marker.lifetime = rospy.Duration(0)  # 무한 지속 (깜박임 방지)

        self.planned_path_pub.publish(marker)

    # ────────────────────────────────────────────────────────────────
    # [추가] 현재 Ego Pose 화살표 Marker 발행
    # ────────────────────────────────────────────────────────────────
    def publish_ego_arrow(self):
        """현재 ego 위치/자세를 빨간색 화살표로 RViz에 발행"""
        if not self.ego_data_received:
            return

        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "nstp_ego"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD

        marker.pose.position.x = self.ego_x
        marker.pose.position.y = self.ego_y
        marker.pose.position.z = 0.0

        yaw = self.ego_heading
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = qz
        marker.pose.orientation.w = qw

        # 화살표 크기 (x: 길이, y: 두께, z: 높이)
        marker.scale.x = 4.0
        marker.scale.y = 1.0
        marker.scale.z = 1.0

        # 빨간색
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        marker.lifetime = rospy.Duration(0)  # 무한 지속 (깜박임 방지)

        self.ego_marker_pub.publish(marker)
        
    def publish_obstacle_arrows(self):
    
        if not self.enable_visualization:
            return

        t = rospy.Time.now()
        for i, ob in enumerate(self.obstacles):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = t
            marker.ns = "nstp_obstacles"
            marker.id = i
            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            # 장애물 위치
            marker.pose.position.x = ob.x
            marker.pose.position.y = ob.y
            marker.pose.position.z = 0.0

            # vx, vy 방향으로 화살표가 향하도록 yaw 계산
            speed = math.sqrt(ob.vx**2 + ob.vy**2)
            if speed > 1e-3:
                # yaw = math.atan2(ob.vy, ob.vx)
                yaw = math.atan2(ob.vy, ob.vx)
            else:
                yaw = 0.0  # 정적 장애물은 그냥 짧은 화살표

            qz = math.sin(yaw / 2.0)
            qw = math.cos(yaw / 2.0)
            marker.pose.orientation.x = 0.0
            marker.pose.orientation.y = 0.0
            marker.pose.orientation.z = qz
            marker.pose.orientation.w = qw

            # 화살표 길이를 속도 크기에 비례하게
            length = max(1.5, speed * 0.5)  # 10 m/s → 5 m 정도
            marker.scale.x = length   # 화살표 길이
            marker.scale.y = 0.7      # 두께
            marker.scale.z = 0.7      # 높이

            # 노란색 (장애물)
            marker.color.r = 1.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 1.0

            # 무한 지속 (깜박임 방지)
            marker.lifetime = rospy.Duration(0)

            self.obs_marker_pub.publish(marker)


    # ────────────────────────────────────────────────────────────────
    # [변경] 메인 루프
    # - 기존: for loop로 5번 테스트 (하드코딩된 장애물, 고정된 init 상태)
    # - 변경: ROS 노드로 실시간 루프 (모라이 토픽 기반 동적 상태)
    # ────────────────────────────────────────────────────────────────
    def run(self):
        """Main control loop"""
        rospy.loginfo("NSTP planner starting...")

        while not rospy.is_shutdown():
            if not self.ego_data_received:
                rospy.logwarn_throttle(1.0, "Waiting for Ego topic data...")
                self.rate.sleep()
                continue

            try:
                # ── 1. Ego state를 Frenet 좌표로 변환 ──
                s0, d0 = self.cart_to_frenet_single(self.ego_x, self.ego_y)

                # ── 2. 헤딩각 오차 계산 ──
                idx = self.planner.kdtree.query([[self.ego_x, self.ego_y]])[1][0]
                idx = min(idx, len(self.planner.seg_u)-1)
                ref_tangent = self.planner.seg_u[idx]
                ref_heading = math.atan2(ref_tangent[1], ref_tangent[0])
                dpsi0 = self.ego_heading - ref_heading
                # Normalize to [-pi, pi]
                dpsi0 = (dpsi0 + math.pi) % (2*math.pi) - math.pi

                # ── 3. 속도 크기 ──
                v0 = math.sqrt(self.ego_vx**2 + self.ego_vy**2)

                # ── 4. 초기 상태 벡터 ──
                init_state = (s0, d0, dpsi0, v0, self.ego_accel, self.ego_steer)

                # ── 5. 목표 s 설정 (인덱스 기반 lookahead) ──
                # Horizon N=40 ≈ 36m 예측이므로, lookahead를 더 크게 설정
                goal_idx = min(idx + self.goal_lookahead, len(self.planner.ref_s)-1)
                goal_s = float(self.planner.ref_s[goal_idx])

                # ── 6. 장애물 정보 업데이트 (접근 속도 기반 가중치) ──
                ego_state = (self.ego_x, self.ego_y, self.ego_vx, self.ego_vy)
                self.planner._obs_to_param(self.obstacles, ego_state)

                # ── 7. NMPC 계산 ──
                tic = rospy.Time.now()
                self.planner.sol = self.planner.solve(init_state, self.planner.sol, goal_s=goal_s)
                solve_time = (rospy.Time.now() - tic).to_sec()

                # ── 8. 제어 명령 추출 + 타이어 지표 + 비용 분석 ──
                a0, delta0, lambda_max, d_min, tire_metrics, cost_breakdown = self.planner.get_summary()

                # ── 8-1. 데이터 로그 파일에 기록 ──
                if self.log_file is not None:
                    try:
                        # 시작 시간 초기화 (첫 루프에서만)
                        if self.start_time is None:
                            self.start_time = rospy.Time.now().to_sec()

                        # 현재 시간 (0초부터 시작)
                        elapsed_time = rospy.Time.now().to_sec() - self.start_time

                        # 한 줄 데이터 작성 (공백으로 구분, 모든 값 소수점 3자리)
                        log_line = (
                            f"{elapsed_time:.3f} {solve_time*1000:.3f} "
                            f"{self.ego_x:.3f} {self.ego_y:.3f} {v0:.3f} "
                            f"{a0:.3f} {delta0:.3f} {lambda_max:.3f} "
                            f"{tire_metrics['F_long']:.3f} {tire_metrics['F_lat']:.3f} "
                            f"{tire_metrics['F_total']:.3f} "
                            f"{tire_metrics['Fz_f_eff']:.3f} {tire_metrics['Fz_r_eff']:.3f} "
                            f"{tire_metrics['lambda_f']:.3f} {tire_metrics['lambda_r']:.3f} "
                            f"{d_min:.3f} "
                            f"{cost_breakdown['cost_d']:.3f} {cost_breakdown['cost_dpsi']:.3f} "
                            f"{cost_breakdown['cost_v']:.3f} {cost_breakdown['cost_acc']:.3f} "
                            f"{cost_breakdown['cost_del']:.3f} {cost_breakdown['cost_deldot']:.3f} "
                            f"{cost_breakdown['cost_jerk']:.3f} {cost_breakdown['cost_lambda']:.3f} "
                            f"{cost_breakdown['cost_goal']:.3f} {cost_breakdown['cost_obs']:.3f} "
                            f"{cost_breakdown['cost_total']:.3f}\n"
                        )

                        self.log_file.write(log_line)
                        self.log_file.flush()  # 즉시 디스크에 기록 (데이터 손실 방지)

                    except Exception as e:
                        rospy.logerr(f"Error writing to log file: {e}")

                # ── 9. 제어 명령 생성 및 발행 ──
                ctrl_cmd = self.create_ctrl_cmd(a0, delta0)
                self.ctrl_cmd_pub.publish(ctrl_cmd)

                # ── 10. 디버그용 제어 정보 발행 ──
                control_msg = Float64MultiArray()
                control_msg.data = [a0, delta0, lambda_max, d_min]
                self.control_pub.publish(control_msg)

                # ── 11. RViz 시각화 ──
                if self.enable_visualization:
                    self.publish_planned_path()
                    self.publish_ego_arrow()
                    self.publish_obstacle_arrows()

                # ── 12. 터미널 출력 ──
                base_log = (
                    f"NSTP: a={a0:.3f} m/s², δ={math.degrees(delta0):.2f}°, "
                    f"λ_max={lambda_max:.3f}, d_min={d_min:.2f}m, "
                    f"solve_time={solve_time*1000:.1f}ms | "
                    f"Tire: λ_f={tire_metrics['lambda_f']:.3f}, λ_r={tire_metrics['lambda_r']:.3f}, "
                    f"Fz_f={tire_metrics['Fz_f_eff']:.0f}N, Fz_r={tire_metrics['Fz_r_eff']:.0f}N, "
                    f"F_total={tire_metrics['F_total']:.1f}N, "
                    f"goal_s={goal_s:.2f}"
                )
                rospy.loginfo(base_log)

                # 비용항 시각화 (옵션)
                if self.visualize_cost:
                    # 크기 순서대로 정렬 (내림차순)
                    cost_items = [
                        ('d', cost_breakdown['cost_d']),
                        ('dpsi', cost_breakdown['cost_dpsi']),
                        ('v', cost_breakdown['cost_v']),
                        ('acc', cost_breakdown['cost_acc']),
                        ('del', cost_breakdown['cost_del']),
                        ('deldot', cost_breakdown['cost_deldot']),
                        ('jerk', cost_breakdown['cost_jerk']),
                        ('lambda', cost_breakdown['cost_lambda']),
                        ('goal', cost_breakdown['cost_goal']),
                        ('obs', cost_breakdown['cost_obs'])
                    ]
                    cost_items_sorted = sorted(cost_items, key=lambda x: x[1], reverse=True)

                    # 크기 순으로 한 줄 문자열 생성
                    cost_str = ", ".join([f"{name}={value:.3f}" for name, value in cost_items_sorted])
                    rospy.loginfo(f"  Cost Breakdown: {cost_str}, TOTAL={cost_breakdown['cost_total']:.3f}")

            except Exception as e:
                rospy.logerr(f"NSTP planning error: {e}")
                import traceback
                traceback.print_exc()

            self.rate.sleep()

# ============================================================================
# [변경] 메인 실행 부분
# - 기존: 테스트용 for loop (하드코딩된 경로, 장애물)
# - 변경: ROS 노드 실행
# ============================================================================
if __name__ == '__main__':
    try:
        node = NSTP_ROS_Node()
        node.run()
    except rospy.ROSInterruptException:
        pass
