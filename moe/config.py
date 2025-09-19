import torch

class Config:
    # 数据配置
    # dataset1
    # data_path = "../data/raw/credit_risk_10000_sample/credit_risk_10000_no_text.csv"
    # label_column = 'label'
    # structured_columns = [
    #     'person_age',  # 个人年龄
    #     'person_income',  # 个人年收入
    #     'person_home_ownership',  # 个人住房拥有情况（如：拥有/租赁）
    #     'person_emp_length',  # 个人在当前公司工作的年数
    #     'loan_intent',  # 贷款意图（如：教育、医疗等）
    #     'loan_grade',  # 贷款等级（通常按信用评分等划分）
    #     'loan_amnt',  # 贷款金额
    #     'loan_int_rate',  # 贷款利率
    #     'loan_status',  # 目前的贷款状态（如：已还清/未还清）
    #     'loan_percent_income',  # 贷款金额占个人收入的比例
    #     'cb_person_default_on_file',  # 个人是否有违约记录
    #     'cb_person_cred_hist_length'  # 个人的信用历史长度（年数）
    # ]
    # role_columns = [ # dataset1-3角色
    #     "risk_analyst_eval",
    #     "industry_specialist_eval",
    #     "legal_advisor_eval"
    # ]
    # role_columns = [  # dataset1-5角色
    #     "risk_analyst_eval",
    #     "employment_stability_eval",
    #     "repayment_intent_eval",
    #     "behavior_bias_eval",
    #     "text_credibility_eval"
    # ]


    # dataset2
    # data_path = "../data/raw/Lending Club Loan Data 2007-2015/3/9578_3roles_170_o3.csv"
    # label_column = 'not.fully.paid'  # 是否未完全还清（1 = 未还清，有风险；0 = 正常还清）
    # structured_columns = [ # 13个结构化特征
    #     'credit.policy',  # 是否符合贷款机构的信贷政策（1 = 是，0 = 否）
    #     'purpose',  # 贷款用途（分类变量，如：debt_consolidation, credit_card 等）
    #     'int.rate',  # 贷款利率（如 0.15 表示 15%）
    #     'installment',  # 每月还款金额
    #     'log.annual.inc',  # 年收入的对数（log(annual income)）
    #     'dti',  # 债务收入比（debt-to-income ratio）
    #     'fico',  # FICO 信用评分（范围通常在 300 - 850）
    #     'days.with.credit.line',  # 信用账户存在的天数（信用记录长度）
    #     'revol.bal',  # 循环信贷余额（如信用卡未还清部分）
    #     'revol.util',  # 循环信贷利用率（如信用卡使用额度百分比）
    #     'inq.last.6mths',  # 过去 6 个月内的信用查询次数（申请贷款/信用卡次数）
    #     'delinq.2yrs',  # 过去 2 年内的违约次数
    #     'public.rec'  # 公开记录数量（如破产、税务纠纷等）
    # ]
    # text_column = "Approval_Summary"

    # role_columns = [ # dataset2-3角色
    #     "repayment_pressure_analysis",
    #     "credit_behavior_analysis",
    #     "loan_usage_analysis"
    # ]
    # role_columns = [  # dataset2-3角色
    #     "role1_text",
    #     "role2_text",
    #     "role3_text"
    # ]
    # role_columns = [  # dataset2-5角色
    #     "credit_risk_eval",
    #     "repayment_ability_eval",
    #     "loan_usage_rationality_eval",
    #     "credit_behavior_auditor",
    #     "repayment_willingness_eval"
    # ]


    # dataset3
    data_path = "../data/raw/Give Me Some Credit/0828/Gemini-3roles-enhance-Give Me Some Credit.csv"
    label_column = 'SeriousDlqin2yrs'  # 目标变量：未来两年内是否发生严重逾期（1=是，0=否）'
    structured_columns = [  # 10个结构化特征（含目标变量）
        'RevolvingUtilizationOfUnsecuredLines',  # 无担保循环信贷利用率（如信用卡额度使用比例）
        'age',  # 年龄（单位：岁）
        'NumberOfTime30-59DaysPastDueNotWorse',  # 过去两年内逾期30-59天的次数（未更严重）
        'DebtRatio',  # 债务收入比（月总债务 / 月总收入）
        'MonthlyIncome',  # 月收入（美元，部分缺失）
        'NumberOfOpenCreditLinesAndLoans',  # 开放的信贷账户和贷款总数（如信用卡、贷款）
        'NumberOfTimes90DaysLate',  # 过去两年内逾期90天以上的次数
        'NumberRealEstateLoansOrLines',  # 房地产类贷款或账户数（如房贷）
        'NumberOfTime60-89DaysPastDueNotWorse',  # 过去两年内逾期60-89天的次数（未更严重）
        'NumberOfDependents'  # 家庭抚养人数（不包括本人，部分缺失）
    ]
    # role_columns = [  # dataset3-3角色
        # "Data_Strategist_Analysis",
        # "Behavioral_Psychologist_Analysis",
        # "Risk_Auditor_Analysis"
    # ]
    text_column = "Behavioral_Psychologist_Analysis"

    # dataset4
    # data_path = "../data/raw/default _of_credit_card_clients/default_1text_4o.csv"
    # label_column = 'dpnm'  # 目标变量（下个月是否违约）：1=违约，0=未违约
    # structured_columns = [ # 23个结构化特征
    #     'LIMIT_BAL',  # 核准授信额度（新台币，NT$）
    #     'SEX',  # 性别编码：1=男，2=女
    #     'EDUCATION',  # 教育程度编码：1=研究生/硕士及以上，2=大学，3=高中，4=其他（数据中可能出现0/5/6，建议归为其他/未知）
    #     'MARRIAGE',  # 婚姻状况编码：1=已婚，2=未婚/单身，3=其他（数据中可能出现0，建议归为其他/未知）
    #     'AGE',  # 年龄（岁）
    #
    #     'PAY_1',  # 还款状态（最近一个月，序数变量；负值如-1表示提前还款，0按时，1=逾期1个月，依此类推；通常对应2005年9月）
    #     'PAY_2',  # 还款状态（上一个月，通常对应2005年8月）
    #     'PAY_3',  # 还款状态（2005年7月）
    #     'PAY_4',  # 还款状态（2005年6月）
    #     'PAY_5',  # 还款状态（2005年5月）
    #     'PAY_6',  # 还款状态（2005年4月）
    #
    #     'BILL_AMT1',  # 账单金额（最近一个月的账单循环余额，通常对应2005年9月，单位NT$）
    #     'BILL_AMT2',  # 账单金额（2005年8月）
    #     'BILL_AMT3',  # 账单金额（2005年7月）
    #     'BILL_AMT4',  # 账单金额（2005年6月）
    #     'BILL_AMT5',  # 账单金额（2005年5月）
    #     'BILL_AMT6',  # 账单金额（2005年4月）
    #
    #     'PAY_AMT1',  # 实际付款金额（最近一个月已还金额，通常对应2005年9月，单位NT$）
    #     'PAY_AMT2',  # 实际付款金额（2005年8月）
    #     'PAY_AMT3',  # 实际付款金额（2005年7月）
    #     'PAY_AMT4',  # 实际付款金额（2005年6月）
    #     'PAY_AMT5',  # 实际付款金额（2005年5月）
    #     'PAY_AMT6',  # 实际付款金额（2005年4月）
    # ]

    # dataset5
    # data_path = "../data/raw/HMEQ_Data/hmeq_1text_170_5mini.csv"
    # label_column = 'BAD'  # 是否违约（1 = 违约/不良，0 = 良好/未违约）
    # structured_columns = [ # 12个结构化特征
    #     'LOAN',  # 贷款金额（美元）
    #     'MORTDUE',  # 抵押贷款到期未还金额 / 抵押贷款剩余未偿本金（美元）
    #     'VALUE',  # 抵押物估值或房产价值（美元）
    #     'REASON',  # 贷款用途（例如：购房、教育、债务合并等）
    #     'JOB',  # 借款人职业类别或岗位类型
    #     'YOJ',  # 在当前工作任职年数（Years on Job，单位：年）
    #     'DEROG',  # 严重不良记录次数（major derogatory reports）
    #     'DELINQ',  # 过去逾期次数或拖欠账户数量（delinquencies）
    #     'CLAGE',  # 信用账户存在时间（账户最早开立到现在，单位：月）
    #     'NINQ',  # 最近的信用查询次数（Number of inquiries）
    #     'CLNO',  # 信用账户总数（number of credit lines/accounts）
    #     'DEBTINC'  # 债务占收入比（Debt-to-Income ratio，通常为小数或百分比）
    # ]

    # 单文本配置
    # text_column = "human_written_summary"
    # MoE新增参数
    num_experts = 12  # 专家数量（建议4-8，根据数据量调整），目前dataset2-6个专家效果较好
    expert_hidden_dim = 512  # 专家网络隐藏层维度


    # 模型配置
    # bert_model_name = "../models/bert-base-chinese"
    bert_model_name = "../models/chinese-roberta-wwm-ext"
    # bert_model_name = "../models/chinese-macbert-base"
    # bert_model_name = "../models/Llama-3.2-3B"

    # text_dim = 768  # BERT输出维度
    structured_dim = len(structured_columns)  # 结构化特征维度
    hidden_dim = 256  # 隐藏层维度
    dropout = 0.2
    freeze_bert = True  # 或 False
    input_mode = "both"  # 'both', 'text_only', 'struct_only'
    use_weighted_sampler = True  # 数据处理
    moe_strategy = "gating"  # 可选: "gating", "average", "max", "attention", "dropout"

    # 训练配置
    max_length = 512  # 单个文本最大长度（不压缩，保留原始长度）
    batch_size = 1024  # 多通道输入需减小batch_size避免显存溢出
    learning_rate = 3e-5
    epochs = 10
    # device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 保存路径
    model_save_path = "../models/checkpoints/150000_3text_roberta_gemini_0913_1024_12_15%_gating_text2_both.pt"