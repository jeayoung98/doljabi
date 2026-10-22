package com.doljabi.common;

import java.util.List;

/** 공통 명세의 페이징 응답. page 는 0부터, size 기본 20 최대 50. */
public record PageResponse<T>(List<T> content, int page, int size, long totalElements, boolean hasNext) {

	public static final int DEFAULT_SIZE = 20;
	public static final int MAX_SIZE = 50;

	/** 이미 정렬된 전체 목록에서 한 페이지를 잘라낸다. */
	public static <T> PageResponse<T> slice(List<T> all, int page, int size) {
		int from = Math.min(page * size, all.size());
		int to = Math.min(from + size, all.size());
		return new PageResponse<>(all.subList(from, to), page, size, all.size(), to < all.size());
	}
}
