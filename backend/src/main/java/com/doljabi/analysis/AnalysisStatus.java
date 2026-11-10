package com.doljabi.analysis;

/** REQUESTED 는 비동기 전환 대비 예약값. 지금은 동기라 PROCESSING 부터 시작한다. */
public enum AnalysisStatus { REQUESTED, PROCESSING, COMPLETED, FAILED, TIMEOUT }
