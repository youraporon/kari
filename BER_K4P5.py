# LEDの個数 K=4, MPSCの素数 p=5 での BER

# ----- インポート -----

import numpy as np
from scipy.integrate import quad  # 積分に用いる
from scipy.special import erf,erfc  # 誤差関数，余誤差関数
import math
import matplotlib.pyplot as plt  # グラフ描画用
from mpl_toolkits.mplot3d import Axes3D # 3次元グラフを描画するための軸オブジェクト

# ----- パラメータ定義 -----

T1_pos = np.array([1.0, 1.0, 0.8]) # 送信機の座標
T2_pos = np.array([1.0, 1.0, 1.0])
T3_pos = np.array([1.0, 1.2, 0.8])
T4_pos = np.array([1.0, 1.2, 1.0])

R1_pos = np.array([2.0, 1.1, 0.9]) # 受信機の座標

psi_c = math.radians(70) # 集光レンズの視野角[rad]
phi_half = math.radians(60) # LEDの半値半角 [rad]
Ar = 0.0001 # PDの受光面積[m^2] 1e-4[m^2] = 1[cm^2] 
g = 1 # 光学フィルタ・集光レンズの利得

LEDs = 4 # LEDの個数
R_wavelength = 650.0      # R-LEDの波長[nm]
G_wavelength = 550.0      # G-LEDの波長[nm]
B_wavelength = 450.0      # B-LEDの波長[nm]
chip_rate = 6.4*10**-8  # チップレート[s]
MPSC_p = 5              # MPSCの素数
Ndim = 1                # 調光レベル
Tr = 300                # 受信機の雑音温度[K]
Ib = 0.1                # バルク漏れ電流[nA]
Is = 10                 # 表面漏れ電流[nA]
Kb = 1.38*(10**-23)     # ボルツマン定数
Rl = 1030               # 受信機の負荷抵抗[omega]

# 以下別の参考文献から設定
Quantum_Efficiency = 0.6  # 量子効率
e = 1.602*10**-19         # 電気素量(電荷の大きさ)[C]
h = 6.626*10**-34         # プランク定数[Js]
c = 2.998*10**8           # 真空中での光速(光速定数)[m/s]

# ----- 通信路利得 -----

def d(p1, p2):
    """
    3次元空間における2点間の距離[m]を計算。
    引数p1, p2はそれぞれNumPy配列。
    """
    return np.linalg.norm(np.array(p1) - np.array(p2))

def psi(Tpos, Rpos):
    """
    LEDからPDへの入射角（psi）を計算。
    
    Args:
        Tpos (list型): 送信機LEDの3次元座標 [x, y, z]。
        Rpos (list型): 受信機PDの3次元座標 [x, y, z]。
    
    Returns:
        float: 入射角 psi [rad]。
        None: ゼロ除算が発生する場合（PDとLEDが同じxy平面上にある場合）。
    """
    # 1. 3次元空間での2点間の距離を計算
    dist_3d = np.linalg.norm(np.array(Tpos) - np.array(Rpos))
    
    # 2. xy平面での2点間の距離を計算
    dist_xy = np.linalg.norm(np.array(Rpos)[:2] - np.array(Tpos)[:2]) # 3次元座標からz座標を除外して距離を計算
    
    # 3. cos(psi) を算出
    if dist_3d == 0:
        # 2点が同じ位置にある場合は角度を計算できない
        print("エラー: PDとLEDが同じ位置にあります。")
        return None
    
    cos_psi = dist_xy / dist_3d # cos(psi) = (xy平面の距離) / (3次元空間の距離)
    
    # 4. psiを算出（arccosを使用）
    cos_psi = np.clip(cos_psi, -1.0, 1.0) # np.arccosは-1から1の範囲外の値を処理するため、値をクリップ
    result = np.arccos(cos_psi)
    
    return result

def h_los(phi, psi, d):
    """
    LED_Txの見通し内での通信路利得 h_los を計算。

    Args:
        phi (float): LEDからPDへの送信光の放射角（単位：ラジアン）。
        psi (float): LEDからPDへの送信光の入射角（単位：ラジアン）。
        d (float): LEDとPDとの間の距離。

    Returns:
        float: 通信路利得 h_los。FOV外の場合は0を返します。
    """
    # 1. ランベルト放射係数m_1を計算
    m = -np.log(2) / np.log(np.cos(phi_half))
    
    # 2. 入射角がFOV内に収まっているかチェック
    if psi > psi_c:
        # FOV外の場合は通信路利得は0
        return 0.0
    
    # 3. 通信路利得の式に基づいて計算
    result = (Ar*(m+1) / (2*np.pi*d**2))*(np.cos(phi)**m)*np.cos(psi)*g
    
    return result

# ----- PDでの放出電子数の平均分散 -----

def PD_mu(ramba_nm,P_r_mW): 
    """
    PDでの平均を計算。

    Args:
        ramba_nm (float): 各色いずれかの波長[nm]。
        P_r_mW: 受信光電力[mW], 送信光電力P_t_mWと通信路利得h_losの乗算を代入

    Returns:
        float: 平均: mu
    """
    Tc = chip_rate            # 1チップ(パルス，スロット)区間の時間[s/chip]
    ramba_m = ramba_nm*10**-9    # 光の波長[m] ([nm]から[m]にして計算)
    hf = h*(c/ramba_m)        # 1つのフォトン(光子)のエネルギー[J], h:プランク定数, f:周波数
    eta = Quantum_Efficiency  # 量子効率
    Ib_A = Ib*10**-9  # Ib[A]
    Is_A = Is*10**-9  # Is[A]

    # 光検出器における出力の平均を計算
    result = Tc*((eta*P_r_mW/hf) + (Ib_A/e)) + (Is_A*Tc/e) 
    return result
    

def PD_sigma(ramba_nm,P_r_mW):
    """
    PDでの分散を計算。

    Args:
        ramba_nm (float): 各色いずれかの波長[nm]。

    Returns:
        float: 分散: sigma
    """
    Tc = chip_rate            # 1チップ区間の時間[s/chip]
    ramba_m = ramba_nm*10**-9   # 光の波長[m] ([nm]から[m]にして計算)
    hf = h*(c/ramba_m)        # 1つのフォトン(光子)のエネルギー[J], h:プランク定数, f:周波数
    eta = Quantum_Efficiency  # 量子効率
    Ib_A = Ib*10**-9  # Ib[A]
    Is_A = Is*10**-9  # Is[A]

    # 光検出器における出力の分散を計算      
    result = Tc*((eta*P_r_mW/hf) + (Ib_A/e)) + (Is_A*Tc/e) + (2*Kb*Tr*Tc/((e**2)*Rl))
    return result

M = MPSC_p # 符号系列数


def Pc_calc(color,P_r_mW):
    """
    各色での正しく判定される受信信号の相関出力分布の計算。

    Args:
        color : R,G,Bの選択
        P_trans: 送信光パワー[dBm]

    Returns:
        Pc: 正しく判定される確率
    """
    K = LEDs
    p = MPSC_p
    if LEDs > p:
        print("生成するMPSCのグループ数：", p, "なのに、","LEDの数：", K)

    # 各種相関器の出力値 (mu:平均, sigma:分散)
    mu1R = (1/K)*(PD_mu(R_wavelength,(80/100)*P_r_mW)*(4*p+12) + PD_mu(G_wavelength,(3/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(8/100)*P_r_mW)*(3*p+13))
    mu1GR = (1/K)*(PD_mu(R_wavelength,(80/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(3/100)*P_r_mW)*(4*p+12) + PD_mu(B_wavelength,(8/100)*P_r_mW)*(3*p+13))
    mu1BR = (1/K)*(PD_mu(R_wavelength,(80/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(3/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(8/100)*P_r_mW)*(4*p+12))
    mu0R = (1/K)*(PD_mu(R_wavelength,(80/100)*P_r_mW)*12 + PD_mu(G_wavelength,(3/100)*P_r_mW)*13 + PD_mu(B_wavelength,(8/100)*P_r_mW)*13)
    sigma1R = (1/K)*(PD_sigma(R_wavelength,(80/100)*P_r_mW)*(4*p+12) + PD_sigma(G_wavelength,(3/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(8/100)*P_r_mW)*(3*p+13))    
    sigma1GR = (1/K)*(PD_sigma(R_wavelength,(80/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(3/100)*P_r_mW)*(4*p+12) + PD_sigma(B_wavelength,(8/100)*P_r_mW)*(3*p+13))    
    sigma1BR = (1/K)*(PD_sigma(R_wavelength,(80/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(3/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(8/100)*P_r_mW)*(4*p+12))    
    sigma0R = (1/K)*(PD_sigma(R_wavelength,(80/100)*P_r_mW)*12 + PD_sigma(G_wavelength,(3/100)*P_r_mW)*13 + PD_sigma(B_wavelength,(8/100)*P_r_mW)*13)
    
    mu1RG = (1/K)*(PD_mu(R_wavelength,(16/100)*P_r_mW)*(4*p+12) + PD_mu(G_wavelength,(71/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(1/100)*P_r_mW)*(3*p+13))
    mu1G = (1/K)*(PD_mu(R_wavelength,(16/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(71/100)*P_r_mW)*(4*p+12) + PD_mu(B_wavelength,(1/100)*P_r_mW)*(3*p+13))
    mu1BG = (1/K)*(PD_mu(R_wavelength,(16/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(71/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(1/100)*P_r_mW)*(4*p+12))
    mu0G = (1/K)*(PD_mu(R_wavelength,(16/100)*P_r_mW)*13 + PD_mu(G_wavelength,(71/100)*P_r_mW)*12 + PD_mu(B_wavelength,(1/100)*P_r_mW)*13)
    sigma1RG = (1/K)*(PD_sigma(R_wavelength,(16/100)*P_r_mW)*(4*p+12) + PD_sigma(G_wavelength,(71/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(1/100)*P_r_mW)*(3*p+13))
    sigma1G = (1/K)*(PD_sigma(R_wavelength,(16/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(71/100)*P_r_mW)*(4*p+12) + PD_sigma(B_wavelength,(1/100)*P_r_mW)*(3*p+13))
    sigma1BG = (1/K)*(PD_sigma(R_wavelength,(16/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(71/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(1/100)*P_r_mW)*(4*p+12))
    sigma0G = (1/K)*(PD_sigma(R_wavelength,(16/100)*P_r_mW)*13 + PD_sigma(G_wavelength,(71/100)*P_r_mW)*12 + PD_sigma(B_wavelength,(1/100)*P_r_mW)*13)

    mu1RB = (1/K)*(PD_mu(R_wavelength,(1/100)*P_r_mW)*(4*p+12) + PD_mu(G_wavelength,(2/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(60/100)*P_r_mW)*(3*p+13))
    mu1GB = (1/K)*(PD_mu(R_wavelength,(1/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(2/100)*P_r_mW)*(4*p+12) + PD_mu(B_wavelength,(60/100)*P_r_mW)*(3*p+13))
    mu1B = (1/K)*(PD_mu(R_wavelength,(1/100)*P_r_mW)*(3*p+13) + PD_mu(G_wavelength,(2/100)*P_r_mW)*(3*p+13) + PD_mu(B_wavelength,(60/100)*P_r_mW)*(4*p+12))
    mu0B = (1/K)*(PD_mu(R_wavelength,(1/100)*P_r_mW)*13 + PD_mu(G_wavelength,(2/100)*P_r_mW)*13 + PD_mu(B_wavelength,(60/100)*P_r_mW)*12)    
    sigma1RB = (1/K)*(PD_sigma(R_wavelength,(1/100)*P_r_mW)*(4*p+12) + PD_sigma(G_wavelength,(2/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(60/100)*P_r_mW)*(3*p+13))
    sigma1GB = (1/K)*(PD_sigma(R_wavelength,(1/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(2/100)*P_r_mW)*(4*p+12) + PD_sigma(B_wavelength,(60/100)*P_r_mW)*(3*p+13))
    sigma1B = (1/K)*(PD_sigma(R_wavelength,(1/100)*P_r_mW)*(3*p+13) + PD_sigma(G_wavelength,(2/100)*P_r_mW)*(3*p+13) + PD_sigma(B_wavelength,(60/100)*P_r_mW)*(4*p+12))
    sigma0B = (1/K)*(PD_sigma(R_wavelength,(1/100)*P_r_mW)*13 + PD_sigma(G_wavelength,(2/100)*P_r_mW)*13 + PD_sigma(B_wavelength,(60/100)*P_r_mW)*12)


    def other_erfc(z,sigma1_C1,sigma0_C1,sigma1_Co1,sigma1_Co2,mu1_C1,mu0_C1,mu1_Co1,mu1_Co2):
        """
            C1 : R,G,Bの選択
            Co1, Co2: 選択色C1以外の残りの2色

        Returns:
            result: 各色のシンボル成功率の式におけるerfc部分
        """
        o1_erfc = erfc((-math.sqrt(sigma1_C1)/math.sqrt(sigma1_Co1))*z - ((mu1_C1-mu1_Co1)/math.sqrt(2*sigma1_Co1)))
        o1_part = ((1/2)*o1_erfc)

        o2_erfc = erfc((-math.sqrt(sigma1_C1)/math.sqrt(sigma1_Co2))*z - ((mu1_C1-mu1_Co2)/math.sqrt(2*sigma1_Co2)))
        o2_part = ((1/2)*o2_erfc)

        othercorre_erfc = erfc((-math.sqrt(sigma1_C1)/math.sqrt(sigma0_C1))*z - ((mu1_C1-mu0_C1)/math.sqrt(2*sigma0_C1)))
        othercorre_part = ((1/2)*othercorre_erfc)**(p-3)

        result = o1_part*o2_part*othercorre_part
        return result
    
    def fz(z):
        """
            z : 積分変数

        Returns:
            result: 各色のシンボル成功率の式の被積分関数
        """
        if color == "R":
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*other_erfc(z, sigma1R, sigma0R, sigma1GR, sigma1BR, mu1R, mu0R, mu1GR, mu1BR)

        elif color == "G":
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*other_erfc(z, sigma1G, sigma0G, sigma1RG, sigma1BG, mu1G, mu0G, mu1RG, mu1BG)

        elif color == "B":
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*other_erfc(z, sigma1B, sigma0B, sigma1RB, sigma1GB, mu1B, mu0B, mu1RB, mu1GB)
            
        elif color == "Rnoninfere":
            child = mu1R-mu0R  # 後のerfc()の分子
            mother = math.sqrt(2*sigma0R)  # 後のerfc()の分母
            othercorre_part = ((1/2)*erfc(-math.sqrt(sigma1R)*z/math.sqrt(sigma0R) - child/mother))**(p-1)
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*othercorre_part

        elif color == "Gnoninfere":
            child = mu1G-mu0G  # 後のerfc()の分子
            mother = math.sqrt(2*sigma0G)  # 後のerfc()の分母
            othercorre_part = ((1/2)*erfc(-math.sqrt(sigma1G)*z/math.sqrt(sigma0G) - child/mother))**(p-1)
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*othercorre_part

        elif color == "Bnoninfere":
            child = mu1B-mu0B  # 後のerfc()の分子
            mother = math.sqrt(2*sigma0B)  # 後のerfc()の分母
            othercorre_part = ((1/2)*erfc(-math.sqrt(sigma1B)*z/math.sqrt(sigma0B) - child/mother))**(p-1)
            result = (1/(math.sqrt(math.pi)))*math.exp(-z**2)*othercorre_part

        return result

    Pc_result, _ = quad(fz, -np.inf, np.inf)  # quadはtupleという型で出力される。(積分値,誤差)の積分値だけ取り出す
    
    return Pc_result

def BER_calc(color,P_receive_mW):
    """
    ビット誤り率の計算 flag：fz_integralvalue参照

    Args:
        color: R,G,Bの選択
        P_mW: 受信光電力[mW]

    Returns:
        float: BER
    """
    
    # 正しく判定される確率Pc
    Pc_value = Pc_calc(color, P_receive_mW)
    
    # シンボル誤りが発生する確率Pe
    ser_value = 1 - Pc_value

    # ビット誤り率BER
    ber_result = (M/(2*(M-1)))*ser_value

    return ber_result

# -------------------グラフ作成-----------------------

dBm_Lower = -35
dBm_Upper = -8

x = []

yR = []
yG = []
yB = []

nonyR = []
nonyG = []
nonyB = []

for i in range(dBm_Lower, dBm_Upper+1, 1):
    x.append(i)  # 横軸：送信光パワー[dBm]
    P_t = i # 送信光パワー
    P_t_mW = 10**(P_t/10)  # [dBm]->[mW]
    P_r_mW = h_los(psi(T1_pos,R1_pos),psi(T1_pos,R1_pos),d(T1_pos,R1_pos))*P_t_mW # 受信光パワー[mW]

    # BER_calc->Pc_calcにてパワー[mW]でBERを計算
    berR = BER_calc("R",P_r_mW)
    berG = BER_calc("G",P_r_mW)
    berB = BER_calc("B",P_r_mW)

    # RGB内干渉なしの場合
    nonberR = BER_calc("Rnoninfere",P_r_mW)
    nonberG = BER_calc("Gnoninfere",P_r_mW)
    nonberB = BER_calc("Bnoninfere",P_r_mW)
    
    #print("R", i, (M/(2*(M-1)))*(1-Pc_calc("R", P_r_mW)))
    #print("G", i, (M/(2*(M-1)))*(1-Pc_calc("G", P_r_mW)))
    #print("B", i, (M/(2*(M-1)))*(1-Pc_calc("B", P_r_mW)))

    # 縦軸：BER
    yR.append(berR)
    yG.append(berG)
    yB.append(berB)
    nonyR.append(nonberR)
    nonyG.append(nonberG)
    nonyB.append(nonberB)

# 目盛線の向き
plt.rcParams['xtick.direction'] = 'in'  # x軸の目盛線が内向き('in')か外向き('out')か双方向か('inout')
plt.rcParams['ytick.direction'] = 'in'  # y軸の目盛線が内向き('in')か外向き('out')か双方向か('inout')

# 軸ラベルの設定
plt.xlabel("Average Transmission optical Power[dBm]",fontsize=18)
plt.ylabel("Bit Error Rate",fontsize=18)

plt.plot(x,yR, "r", label="")
plt.plot(x,yG, "g", label="")
plt.plot(x,yB, "b", label="")

plt.plot(x,nonyR, "r--", label="")
plt.plot(x,nonyG, "g--", label="")
plt.plot(x,nonyB, "b--", label="")

# 凡例の出力
plt.legend(loc = "lower left")

#  目盛の幅と長さ
plt.tick_params(width = 1, length = 8)

# 軸の目盛設定
plt.yscale('log')  # y軸を対数目盛に

# 軸の目盛の(最小値,最大値)を設定
plt.xlim(dBm_Lower, dBm_Upper)
plt.ylim(10**-8, 10**0)

# 軸の目盛の表示値を設定
xticks_line = []
for i in np.arange(dBm_Lower, dBm_Upper+1, 5):
    xticks_line.append(i)
xticks_line.append(dBm_Upper)
plt.xticks(xticks_line)

plt.minorticks_on()  # 補助目盛の表示

plt.show()  # グラフの描画
