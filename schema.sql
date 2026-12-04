-- PaperTrail MySQL Schema  (MySQL 8.0+)
-- 个人单机版：向量以 BLOB(float32) 存 MySQL，检索在进程内 numpy 精确计算
SET NAMES utf8mb4;

CREATE DATABASE IF NOT EXISTS papertrail
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE papertrail;

-- ---------- 用户与会话 ----------
CREATE TABLE IF NOT EXISTS users (
  id            CHAR(36)     NOT NULL PRIMARY KEY,
  username      VARCHAR(64)  NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS sessions (
  token      CHAR(64)   NOT NULL PRIMARY KEY,
  user_id    CHAR(36)   NOT NULL,
  expires_at DATETIME   NOT NULL,
  created_at DATETIME   NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_sessions_user (user_id),
  CONSTRAINT fk_sessions_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- ---------- 文档 ----------
CREATE TABLE IF NOT EXISTS documents (
  id              CHAR(36)     NOT NULL PRIMARY KEY,
  user_id         CHAR(36)     NOT NULL,
  title           VARCHAR(512) NOT NULL,
  authors         VARCHAR(512) NULL,
  pub_year        INT          NULL,
  venue           VARCHAR(255) NULL,
  doi             VARCHAR(255) NULL,
  storage_path    VARCHAR(512) NOT NULL,
  file_hash       CHAR(64)     NULL,
  file_size       INT          NULL,
  status          VARCHAR(16)  NOT NULL DEFAULT 'uploaded',
  page_count      INT          NULL,
  chunk_count     INT          NULL,
  text_chars      INT          NULL,
  embedding_model VARCHAR(128) NULL,
  error_message   VARCHAR(512) NULL,
  created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  KEY idx_doc_user (user_id),
  KEY idx_doc_status (status),
  KEY idx_doc_hash (file_hash),
  CONSTRAINT fk_doc_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- 每页原文：引用摘要、页码定位、原文高亮都用它
CREATE TABLE IF NOT EXISTS pages (
  id          BIGINT      NOT NULL AUTO_INCREMENT PRIMARY KEY,
  document_id CHAR(36)    NOT NULL,
  page_number INT         NOT NULL,
  content     MEDIUMTEXT  NOT NULL,
  char_count  INT         NOT NULL DEFAULT 0,
  UNIQUE KEY uk_page (document_id, page_number),
  CONSTRAINT fk_page_doc FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- ---------- 分块与向量 ----------
CREATE TABLE IF NOT EXISTS chunks (
  id          CHAR(36)    NOT NULL PRIMARY KEY,
  document_id CHAR(36)    NOT NULL,
  user_id     CHAR(36)    NOT NULL,
  chunk_index INT         NOT NULL,
  page_start  INT         NOT NULL,
  page_end    INT         NOT NULL,
  content     MEDIUMTEXT  NOT NULL,
  token_count INT         NOT NULL DEFAULT 0,
  dense       BLOB        NOT NULL,          -- float32[1024] 原始字节
  sparse      JSON        NOT NULL,          -- {token_id(str): weight}
  created_at  DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uk_chunk (document_id, chunk_index),
  KEY idx_chunk_user (user_id),
  CONSTRAINT fk_chunk_doc FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- ---------- 会话 ----------
CREATE TABLE IF NOT EXISTS conversations (
  id          CHAR(36)     NOT NULL PRIMARY KEY,
  document_id CHAR(36)     NOT NULL,
  user_id     CHAR(36)     NOT NULL,
  title       VARCHAR(255) NOT NULL DEFAULT '新对话',
  created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_conv_doc (document_id),
  CONSTRAINT fk_conv_doc  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  CONSTRAINT fk_conv_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS messages (
  id              CHAR(36)  NOT NULL PRIMARY KEY,
  conversation_id CHAR(36)  NOT NULL,
  user_id         CHAR(36)  NOT NULL,
  role            VARCHAR(16) NOT NULL,
  content         MEDIUMTEXT NOT NULL,
  citations_json  JSON      NULL,
  meta_json       JSON      NULL,           -- 延迟、top_k、得分、是否拒答
  created_at      DATETIME  NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_msg_conv (conversation_id, created_at),
  CONSTRAINT fk_msg_conv FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- ---------- 知识卡片 ----------
CREATE TABLE IF NOT EXISTS knowledge_cards (
  id              CHAR(36)  NOT NULL PRIMARY KEY,
  user_id         CHAR(36)  NOT NULL,
  document_id     CHAR(36)  NOT NULL,
  conversation_id CHAR(36)  NULL,
  message_id      CHAR(36)  NULL,
  question        TEXT      NOT NULL,
  answer          MEDIUMTEXT NOT NULL,
  citations_json  JSON      NULL,
  note            TEXT      NULL,
  tags            VARCHAR(255) NULL,
  created_at      DATETIME  NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_card_user (user_id),
  CONSTRAINT fk_card_doc  FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
  CONSTRAINT fk_card_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB;
