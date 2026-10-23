package com.doljabi.app.core.data.local

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

// 토큰은 앱 전용 저장소(DataStore)에 둔다. 다른 앱은 읽지 못하고, 백업에서도 뺐다
// (res/xml/data_extraction_rules.xml). 암호화는 하지 않는다 (S15P31A203-200 결정)
private val Context.authDataStore: DataStore<Preferences> by preferencesDataStore(name = "auth")

@Singleton
class DataStoreTokenStore @Inject constructor(@ApplicationContext private val context: Context) :
    TokenStore {

    override val isLoggedIn = context.authDataStore.data.map { it[REFRESH_TOKEN] != null }

    override suspend fun accessToken(): String? = context.authDataStore.data.first()[ACCESS_TOKEN]

    override suspend fun refreshToken(): String? = context.authDataStore.data.first()[REFRESH_TOKEN]

    override suspend fun save(accessToken: String, refreshToken: String) {
        context.authDataStore.edit {
            it[ACCESS_TOKEN] = accessToken
            it[REFRESH_TOKEN] = refreshToken
        }
    }

    override suspend fun clear() {
        context.authDataStore.edit { it.clear() }
    }

    private companion object {
        val ACCESS_TOKEN = stringPreferencesKey("access_token")
        val REFRESH_TOKEN = stringPreferencesKey("refresh_token")
    }
}
