from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime, timezone

Base = declarative_base()


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)

class Technician(Base):
    __tablename__ = 'technicians'
    id = Column(Integer, primary_key=True)
    name = Column(String, unique=True)
    gender = Column(String, nullable=True)      # 新增性别字段
    strength = Column(String, nullable=True)    # 新增力气/倾向性字段
    schedules = relationship("TechnicianSchedule", back_populates="technician", cascade="all, delete-orphan")

class TechnicianSchedule(Base):
    __tablename__ = 'technician_schedules'
    id = Column(Integer, primary_key=True)
    technician_id = Column(Integer, ForeignKey('technicians.id'))
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=False)
    status = Column(String, nullable=False)  # 'busy' or 'free'
    appointment_id = Column(Integer, nullable=True)
    technician = relationship("Technician", back_populates="schedules")

class KnowledgeDocument(Base):
    __tablename__ = 'knowledge_documents'
    id = Column(Integer, primary_key=True)
    content = Column(Text, nullable=False)
    category = Column(String, nullable=False)
    keywords = Column(JSON, nullable=True)  # 存储关键词列表
    embedding = Column(JSON, nullable=True)  # 存储嵌入向量
    created_at = Column(DateTime, default=utc_now)
    updated_at = Column(DateTime, default=utc_now, onupdate=utc_now)
    is_active = Column(Integer, default=1)  # 软删除标记

class UserBehavior(Base):
    __tablename__ = 'user_behaviors'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')  # 单用户场景使用默认用户ID
    action_type = Column(String, nullable=False)  # 'appointment', 'consultation', 'inquiry'
    action_data = Column(JSON, nullable=True)  # 存储行为相关的详细数据
    technician_id = Column(Integer, ForeignKey('technicians.id'), nullable=True)
    session_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=utc_now)
    technician = relationship("Technician")

class UserPreference(Base):
    __tablename__ = 'user_preferences'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')
    preference_type = Column(String, nullable=False)  # 'technician', 'time', 'service', 'duration'
    preference_value = Column(String, nullable=False)
    confidence_score = Column(Integer, default=1)  # 偏好的置信度（出现次数）
    last_updated = Column(DateTime, default=utc_now, onupdate=utc_now)

class UserRecommendation(Base):
    __tablename__ = 'user_recommendations'
    id = Column(Integer, primary_key=True)
    user_id = Column(String, nullable=False, default='default_user')
    recommendation_type = Column(String, nullable=False)  # 'technician_available', 'return_reminder', 'service_suggestion'
    content = Column(Text, nullable=False)
    technician_id = Column(Integer, ForeignKey('technicians.id'), nullable=True)
    is_sent = Column(Integer, default=0)  # 是否已发送
    created_at = Column(DateTime, default=utc_now)
    sent_at = Column(DateTime, nullable=True)
    technician = relationship("Technician")


class RecommendationRun(Base):
    __tablename__ = "recommendation_runs"

    id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    conversation_id = Column(String, nullable=False, index=True)
    request_context = Column(JSON, nullable=False)
    strategy_version = Column(String, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    candidates = relationship(
        "RecommendationCandidate",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="RecommendationCandidate.rank",
    )
    outcome = relationship(
        "RecommendationOutcome",
        back_populates="run",
        cascade="all, delete-orphan",
        uselist=False,
    )


class RecommendationCandidate(Base):
    __tablename__ = "recommendation_candidates"

    id = Column(Integer, primary_key=True)
    run_id = Column(String, ForeignKey("recommendation_runs.id"), nullable=False, index=True)
    technician_id = Column(Integer, ForeignKey("technicians.id"), nullable=False)
    rank = Column(Integer, nullable=False)
    score = Column(Float, nullable=False)
    reasons = Column(JSON, nullable=False)
    reason_codes = Column(JSON, nullable=False)
    feature_snapshot = Column(JSON, nullable=False)
    availability_snapshot = Column(JSON, nullable=False)
    run = relationship("RecommendationRun", back_populates="candidates")
    technician = relationship("Technician")


class RecommendationOutcome(Base):
    __tablename__ = "recommendation_outcomes"

    id = Column(Integer, primary_key=True)
    run_id = Column(
        String,
        ForeignKey("recommendation_runs.id"),
        nullable=False,
        unique=True,
        index=True,
    )
    selected_technician_id = Column(Integer, ForeignKey("technicians.id"), nullable=True)
    outcome_type = Column(String, nullable=False)
    created_at = Column(DateTime, default=utc_now, nullable=False)
    run = relationship("RecommendationRun", back_populates="outcome")
    selected_technician = relationship("Technician")
